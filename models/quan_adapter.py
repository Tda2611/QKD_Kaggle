import logging
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils.inc_net import QuanAdapterNet
from models.base import BaseLearner
from utils.toolkit import tensor2numpy
from utils.run_info import log_run_info
from torch.distributions.multivariate_normal import MultivariateNormal
from backbone.paper_qkd import TaskInteractionDistillation, sparsity_regularization, utility_routing_loss, utility_sample_diagnostics
import time
num_workers = 4

class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network = QuanAdapterNet(args, args.get("pretrained", True))

        self.args = args
        self.batch_size = args["batch_size"]
        # Kaggle T4 sessions commonly expose four safe worker processes.
        # Keep this configurable to avoid silently creating an oversized loader.
        self.num_workers = int(args.get("num_workers", num_workers))
        self.init_lr = args["init_lr"]
        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.min_lr = args["min_lr"]
        self.init_cls = args["init_cls"]
        self.inc = args["increment"]

        self.quantum_epochs = args["quantum_epochs"]
        self.method_variant = args.get("method_variant", "anchor_router")
        self.paper_qkd = self.method_variant == "paper_qkd"
        self.lambda_kd = args.get("lambda_kd", 1.0)
        self.lambda_sparse = args.get("lambda_sparse", 0.05)
        self.lambda_route = float(args.get("lambda_route", 0.0))
        self.lambda_utility = args.get("lambda_utility", 0.0)
        self.utility_temperature = args.get("utility_temperature", 1.0)
        if self.lambda_utility < 0 or self.utility_temperature <= 0:
            raise ValueError('lambda_utility must be nonnegative and utility_temperature positive')
        if self.lambda_utility and (not self.paper_qkd or args.get('training_routing') != 'include_current_fused' or args.get('routing_controller') != 'quantum'):
            raise ValueError('utility loss requires paper_qkd, include_current_fused and quantum router')
        self.sparsity_mode = args.get("sparsity_mode", "paper_exact")
        self.classifier_alignment = args.get("classifier_alignment", True)
        self.ca_stats_consistent = bool(args.get("ca_stats_consistent", False))
        self.ca_head_only = bool(args.get("ca_head_only", False))
        self.adaptation_mode = args.get("adaptation_mode", "full")
        if self.adaptation_mode not in ("full", "headonly", "firstonly"):
            raise ValueError("adaptation_mode must be full, headonly or firstonly")
        if self.adaptation_mode != "full" and not self.paper_qkd:
            raise ValueError("adaptation_mode controls require method_variant=paper_qkd")
        self._network.backbone.adaptation_mode = self.adaptation_mode
        if self.ca_stats_consistent and not self.paper_qkd:
            raise ValueError("ca_stats_consistent requires method_variant=paper_qkd")
        self.lca_lambda = float(args.get("lca_lambda", 0.0))
        self.lca_noise_scale = float(args.get("lca_noise_scale", 0.05))
        self.lambda_adapter_robust = float(args.get("lambda_adapter_robust", 0.0))
        self.adapter_robust_noise = float(args.get("adapter_robust_noise", 0.01))
        if min(self.lca_lambda, self.lca_noise_scale, self.lambda_adapter_robust, self.adapter_robust_noise) < 0:
            raise ValueError("robustness parameters must be nonnegative")
        self.task_interaction_kd = TaskInteractionDistillation(
            temperature=args.get("kd_temperature", 1.0)
        )

        self.ca_lr = args["ca_lr"]
        self.crct_epochs = args["crct_epochs"]
        self.cls_mean = dict()
        self.cls_cov = dict()
        self.cls2task = dict()

        for n, p in self._network.backbone.named_parameters():
            if (
                'adapter' not in n
                and 'head' not in n
                and 'quantum' not in n
                and 'qgtm' not in n
            ):
                p.requires_grad = False
        
        total_params = sum(p.numel() for p in self._network.backbone.parameters())
        logging.info(f'{total_params:,} model total parameters.')
        total_trainable_params = sum(p.numel() for p in self._network.backbone.parameters() if p.requires_grad)
        logging.info(f'{total_trainable_params:,} model training parameters.')

        if total_params != total_trainable_params:
            for name, param in self._network.backbone.named_parameters():
                if param.requires_grad:
                    logging.info("{}: {}".format(name, param.numel()))

    def after_task(self):
        self._known_classes = self._total_classes

    def get_cls_range(self, task_id):
        if task_id == 0:
            start_cls = 0
            end_cls = self.init_cls
        else:
            start_cls = self.init_cls + (task_id - 1) * self.inc
            end_cls = start_cls + self.inc
        return start_cls, end_cls

    def get_task_id_from_class(self, class_id):
        if class_id < self.init_cls:
            return 0
        else:
            return 1 + (class_id - self.init_cls) // self.inc

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        logging.info(f"Learning on {self._known_classes}-{self._total_classes}")

        # 准备数据
        self.train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="train")
        self.data_manager = data_manager
        self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)
        test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test" )
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)

        if len(self._multiple_gpus) > 1:
            logging.info('Using Multiple GPUs')
            self._network = nn.DataParallel(self._network, self._multiple_gpus)

        # 两阶段训练
        self._train(self.train_loader, self.test_loader)
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module
        

    def _train(self, train_loader, test_loader):
        self._network.backbone.to(self._device)
        log_run_info(self.args, self._network.backbone, self._cur_task)

        # ========== 性能统计：训练阶段 ==========
        torch.cuda.reset_peak_memory_stats(self._device)
        train_start_time = time.time()

        # 阶段1: 训练adapter
        logging.info(f"Stage 1: Training Adapter for Task {self._cur_task}")
        optimizer = self.get_optimizer(self._network.backbone)
        scheduler = self.get_scheduler(optimizer)

        adapter_start_time = time.time()
        self._init_train(train_loader, test_loader, optimizer, scheduler)
        adapter_end_time = time.time()
        adapter_time = adapter_end_time - adapter_start_time

        if self.adaptation_mode == "full" or (self.adaptation_mode == "firstonly" and self._cur_task == 0):
            self._network.backbone.add_adapter_to_list()

        # 阶段2: 训练量子识别器
        if self.paper_qkd:
            # QGTM is optimized jointly with the current adapter.  In the
            # paper-exact mode its signal is QKD; the ablation also uses CE.
            quantum_time = 0.0
        else:
            logging.info(f"Stage 2: Training Quantum Task Identifier for Task {self._cur_task}")
            quantum_start_time = time.time()
            self._train_quantum_identifier(train_loader)
            quantum_end_time = time.time()
            quantum_time = quantum_end_time - quantum_start_time

        if self.classifier_alignment:
            self._compute_mean(self._network)
            if self._cur_task > 0:
                self.classifer_align(self._network)

        if self.args.get("log_ncm", False):
            self._ncm_diagnostic()
        if self.args.get("log_mode_eval", False):
            try:
                self._mode_eval()
            except Exception as exc:  # diagnostic only: never kill a training run
                logging.info("MODE_EVAL_FAILED task {}: {!r}".format(self._cur_task, exc))
        if self.args.get("log_logit_diag", False):
            try:
                self._logit_diagnostic()
            except Exception as exc:  # diagnostic only: never kill a training run
                logging.info("LOGIT_DIAG_FAILED task {}: {!r}".format(self._cur_task, exc))

        train_end_time = time.time()
        total_train_time = train_end_time - train_start_time
        peak_memory_train = torch.cuda.max_memory_allocated(self._device) / (1024**3)  # GB

        # 记录训练性能统计
        logging.info("=" * 60)
        logging.info(f"[TRAINING PERFORMANCE] Task {self._cur_task}")
        logging.info(f"  Adapter Training Time: {adapter_time:.2f}s")
        logging.info(f"  Quantum Training Time: {quantum_time:.2f}s")
        logging.info(f"  Total Training Time: {total_train_time:.2f}s")
        logging.info(f"  Peak Memory (Training): {peak_memory_train:.3f} GB")
        logging.info("=" * 60)
    
    def get_optimizer(self, model):
        base_params = [p for name, p in model.named_parameters() if 'adapter' in name and p.requires_grad]
        base_fc_params = [p for name, p in model.named_parameters() if 'adapter' not in name and p.requires_grad]
        base_params = {'params': base_params, 'lr': self.init_lr, 'weight_decay': self.weight_decay}
        base_fc_params = {'params': base_fc_params, 'lr': self.init_lr *0.1, 'weight_decay': self.weight_decay}
        network_params = [base_params, base_fc_params]
        
        if self.args['optimizer'] == 'sgd':
            optimizer = optim.SGD(
                network_params, 
                momentum=0.9,
            )
        elif self.args['optimizer'] == 'adam':
            optimizer = optim.Adam(
                network_params,
            )
            
        elif self.args['optimizer'] == 'adamw':
            optimizer = optim.AdamW(
                network_params,
            )
        return optimizer
    
    def get_scheduler(self, optimizer):
        if self.args["scheduler"] == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.args['epochs'], eta_min=self.min_lr)
        elif self.args["scheduler"] == 'steplr':
            scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=self.args["init_milestones"], gamma=self.args["init_lr_decay"])
        elif self.args["scheduler"] == 'constant':
            scheduler = None

        return scheduler
    
    def _train_quantum_identifier(self, train_loader):
        # 检查是否有可训练参数
        quantum_params = list(self._network.backbone.quantum_identifier.parameters())
        has_trainable_params = len(quantum_params) > 0 and any(p.requires_grad for p in quantum_params)

        # 设置当前任务ID
        self._network.backbone.quantum_identifier.set_task_id(self._cur_task)

        # 如果没有可训练参数（如cosine/mlp/attention），只进行锚点更新，不训练
        if not has_trainable_params:
            logging.info(f"Task Identifier has no trainable parameters, only updating anchors...")

            # 记录时间
            quantum_start_time = time.time()

            self._network.eval()  # 设置为eval模式
            with torch.no_grad():
                for _, (_, inputs, targets) in enumerate(train_loader):
                    inputs = inputs.to(self._device)
                    features = self._extract_backbone_features(inputs)['features']

                    # 只更新锚点，不计算损失
                    _ = self._network.backbone.quantum_identifier(
                        features, task_id=self._cur_task, mode='training'
                    )

            quantum_end_time = time.time()
            quantum_time = quantum_end_time - quantum_start_time

            # 获取锚点信息
            task_info = self._network.backbone.quantum_identifier.get_task_info()
            logging.info(f"Anchor update completed in {quantum_time:.2f}s")
            logging.info(f"Task {self._cur_task} anchor info: {task_info}")
            return

        # 如果有可训练参数（如quantum），进行正常训练
        optimizer = optim.Adam(quantum_params, lr=self.init_lr, weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.quantum_epochs, eta_min=self.min_lr
        )

        # 记录每个epoch的时间和吞吐量
        quantum_epoch_times = []
        quantum_epoch_throughputs = []

        # ========== 组件级 Runtime Breakdown ==========
        routing_component_times = {
            'backbone_forward': [],
            'routing_forward': [],
            'loss_computation': [],
            'backward': [],
            'optimizer_step': []
        }

        prog_bar = tqdm(range(self.quantum_epochs), desc="Training Quantum Identifier")
        for epoch in prog_bar:
            epoch_start_time = time.time()
            self._network.train()

            # 在每个epoch开始时重置样本计数
            self._network.backbone.quantum_identifier.reset_epoch_counts(self._cur_task)

            losses = 0.0
            separation_losses = 0.0
            total_samples = 0
            samples_processed = 0

            # 每个epoch的组件时间累计
            epoch_routing_times = {
                'backbone_forward': 0.0,
                'routing_forward': 0.0,
                'loss_computation': 0.0,
                'backward': 0.0,
                'optimizer_step': 0.0
            }

            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs = inputs.to(self._device)

                # Backbone Forward (无梯度)
                t0 = time.time()
                with torch.no_grad():
                    features = self._extract_backbone_features(inputs)['features']
                torch.cuda.synchronize(self._device)
                t1 = time.time()
                epoch_routing_times['backbone_forward'] += (t1 - t0)

                # Routing (Task Identifier) Forward
                t2 = time.time()
                quantum_states = self._network.backbone.quantum_identifier(
                    features, task_id=self._cur_task, mode='training'
                )
                torch.cuda.synchronize(self._device)
                t3 = time.time()
                epoch_routing_times['routing_forward'] += (t3 - t2)

                # Loss Computation
                t4 = time.time()
                intra_task_loss = self._compute_clustering_loss(quantum_states)
                torch.cuda.synchronize(self._device)
                t5 = time.time()
                epoch_routing_times['loss_computation'] += (t5 - t4)

                # Backward
                t6 = time.time()
                optimizer.zero_grad()
                intra_task_loss.backward()
                torch.cuda.synchronize(self._device)
                t7 = time.time()
                epoch_routing_times['backward'] += (t7 - t6)

                # Optimizer Step
                t8 = time.time()
                optimizer.step()
                torch.cuda.synchronize(self._device)
                t9 = time.time()
                epoch_routing_times['optimizer_step'] += (t9 - t8)

                # EMA参数更新 - 在每次训练步骤后
                self._network.backbone.quantum_identifier.update_ema()

                losses += intra_task_loss.item()
                total_samples += inputs.size(0)
                samples_processed += inputs.size(0)

                # 记录分离损失（仅用于监控）
                if self._cur_task > 0:
                    with torch.no_grad():
                        sep_loss = self._compute_anchor_separation_loss(quantum_states)
                        separation_losses += sep_loss.item()

            # 记录每个epoch的组件时间
            for key in routing_component_times:
                routing_component_times[key].append(epoch_routing_times[key])

            scheduler.step()

            epoch_end_time = time.time()
            epoch_time = epoch_end_time - epoch_start_time
            epoch_throughput = samples_processed / epoch_time

            quantum_epoch_times.append(epoch_time)
            quantum_epoch_throughputs.append(epoch_throughput)

            avg_loss = losses / len(train_loader)
            avg_separation = separation_losses / len(train_loader) if self._cur_task > 0 else 0.0

            # 获取锚点信息
            task_info = self._network.backbone.quantum_identifier.get_task_info()
            current_task_info = task_info.get(f'task_{self._cur_task}', {'active_anchors': 0, 'total_samples': 0})

            info = f"Quantum Epoch {epoch + 1}/{self.quantum_epochs} => Loss {avg_loss:.3f}, Sep {avg_separation:.3f}, Anchors {current_task_info['active_anchors']}, Samples {current_task_info['total_samples']}, Time {epoch_time:.2f}s, Throughput {epoch_throughput:.2f} imgs/s"
            prog_bar.set_description(info)

        logging.info(info)
        logging.info(f"Task {self._cur_task} final anchor info: {task_info}")

        # 记录平均量子训练性能
        avg_quantum_epoch_time = np.mean(quantum_epoch_times)
        avg_quantum_epoch_throughput = np.mean(quantum_epoch_throughputs)
        logging.info(f"[QUANTUM TRAINING] Avg Epoch Time: {avg_quantum_epoch_time:.2f}s, Avg Throughput: {avg_quantum_epoch_throughput:.2f} imgs/s")

        # ========== 组件级 Runtime Breakdown 统计 ==========
        logging.info("=" * 80)
        logging.info(f"[COMPONENT-LEVEL RUNTIME BREAKDOWN] Task {self._cur_task} - Routing Training")
        logging.info("-" * 80)
        total_routing_time = 0.0
        for component, times in routing_component_times.items():
            avg_time = np.mean(times)
            total_routing_time += avg_time
            logging.info(f"  {component:25s}: {avg_time:8.3f}s per epoch")

        logging.info("-" * 80)
        for component, times in routing_component_times.items():
            avg_time = np.mean(times)
            percentage = (avg_time / total_routing_time * 100) if total_routing_time > 0 else 0
            logging.info(f"  {component:25s}: {percentage:6.2f}%")
        logging.info("=" * 80)

        # 任务完成后，重新初始化EMA参数以反映当前状态
        self._network.backbone.quantum_identifier._init_ema_params()
        logging.info(f"EMA parameters reinitialized for Task {self._cur_task}")

    def _compute_clustering_loss(self, quantum_states):
        """计算聚类损失 - 鼓励量子态分布紧凑 + 任务间锚点分离"""
        # 检查是否为复数（量子态）还是实数（其他方法）
        if torch.is_complex(quantum_states):
            # 将复数量子态转换为实数表示（使用概率幅度）
            # 在量子计算中，我们关心的是 |ψ|² 概率分布
            quantum_probs = torch.abs(quantum_states) ** 2  # [B, state_dim]
        else:
            # 对于非量子方法，直接使用特征
            quantum_probs = quantum_states

        # 1. 计算批次内的方差损失，鼓励紧凑聚类
        batch_mean = torch.mean(quantum_probs, dim=0)
        distances = torch.norm(quantum_probs - batch_mean.unsqueeze(0), dim=-1)
        variance_loss = torch.mean(distances)

        # 2. 正则化损失：防止量子态塌缩到同一点
        pairwise_distances = torch.cdist(quantum_probs, quantum_probs, p=2)
        mask = torch.eye(quantum_probs.size(0), device=quantum_probs.device).bool()
        pairwise_distances = pairwise_distances.masked_fill(mask, float('inf'))
        min_distance = torch.min(pairwise_distances)
        diversity_loss = torch.max(
            torch.tensor(0.1, device=quantum_probs.device) - min_distance,
            torch.tensor(0.0, device=quantum_probs.device)
        )

        # 3. 任务间锚点分离损失 - 防止灾难性遗忘
        separation_loss = self._compute_anchor_separation_loss(quantum_states)

        # 总损失：平衡聚类紧凑性、多样性和任务分离
        total_loss = variance_loss + 0.1 * diversity_loss + 0.5 * separation_loss

        return total_loss

    def _compute_anchor_separation_loss(self, current_quantum_states):
        """计算任务间锚点分离损失"""
        if self._cur_task == 0:
            # 第一个任务没有需要分离的旧锚点
            return torch.tensor(0.0, device=current_quantum_states.device)

        quantum_identifier = self._network.backbone.quantum_identifier
        separation_loss = torch.tensor(0.0, device=current_quantum_states.device)

        # 检查是否为复数（量子态）还是实数（其他方法）
        if torch.is_complex(current_quantum_states):
            # 将当前量子态转换为概率分布
            current_probs = torch.abs(current_quantum_states) ** 2
        else:
            current_probs = current_quantum_states

        # 计算与所有旧任务锚点的分离损失
        for old_task_id in range(self._cur_task):
            if not quantum_identifier.task_active[old_task_id]:
                continue

            # 获取旧任务的锚点
            for anchor_idx in range(quantum_identifier.anchors_per_task):
                if quantum_identifier.anchor_counts[old_task_id, anchor_idx] > 0:
                    old_anchor = quantum_identifier.task_anchors[old_task_id, anchor_idx]

                    # 检查旧锚点是否为复数
                    if torch.is_complex(old_anchor):
                        old_anchor_probs = torch.abs(old_anchor) ** 2  # [state_dim]
                    else:
                        old_anchor_probs = old_anchor

                    # 计算当前样本与旧锚点的距离
                    # 我们希望最小化相似度，即最大化距离
                    batch_size = current_probs.size(0)
                    old_anchor_expanded = old_anchor_probs.unsqueeze(0).expand(batch_size, -1)

                    # 使用负数的余弦相似度作为分离损失
                    # 余弦相似度越高，分离损失越大
                    similarities = torch.cosine_similarity(current_probs, old_anchor_expanded, dim=1)

                    # 将相似度转换为分离损失：相似度高时损失大
                    anchor_separation = torch.mean(torch.clamp(similarities, min=0.0))
                    separation_loss += anchor_separation

        return separation_loss

    def _init_train(self, train_loader, test_loader, optimizer, scheduler):
        epochs = self.args["epochs"]
        prog_bar = tqdm(range(epochs))

        # 记录每个epoch的时间和吞吐量
        epoch_times = []
        epoch_throughputs = []

        # ========== 组件级 Runtime Breakdown ==========
        component_times = {
            'backbone_forward': [],
            'adapter_forward': [],
            'loss_computation': [],
            'backward': [],
            'optimizer_step': []
        }

        for _, epoch in enumerate(prog_bar):
            epoch_start_time = time.time()
            self._network.backbone.train()
            if self.paper_qkd:
                self._network.backbone.refresh_current_task_representation()

            losses = 0.0
            ce_losses = 0.0
            kd_losses = 0.0
            sparse_losses = 0.0
            utility_losses = 0.0
            utility_sum = None
            utility_count = 0
            utility_max_sum = utility_entropy_sum = utility_gap_sum = 0.0
            utility_selection_counts = None
            utility_grad_norm_sum = 0.0
            utility_grad_steps = 0
            alpha_sum = None
            alpha_count = 0
            qgtm_grad_norm_sum = 0.0
            qgtm_grad_steps = 0
            correct, total = 0, 0
            samples_processed = 0

            # 每个epoch的组件时间累计
            epoch_component_times = {
                'backbone_forward': 0.0,
                'adapter_forward': 0.0,
                'loss_computation': 0.0,
                'backward': 0.0,
                'optimizer_step': 0.0
            }

            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)

                # Backbone + Adapter Forward
                t0 = time.time()
                outputs = self._network(inputs, test=False)
                torch.cuda.synchronize(self._device)
                t1 = time.time()
                epoch_component_times['adapter_forward'] += (t1 - t0)

                # Loss Computation
                t2 = time.time()
                raw_logits = outputs["logits"][:, :self._total_classes]
                logits = raw_logits.clone()
                logits[:, :self._known_classes] = float('-inf')
                loss_ce = F.cross_entropy(logits, targets.long())
                loss_kd = raw_logits.new_zeros(())
                loss_sparse = raw_logits.new_zeros(())
                loss_utility = raw_logits.new_zeros(())
                loss_route = raw_logits.new_zeros(())
                loss_adapter_robust = raw_logits.new_zeros(())
                if self.lambda_adapter_robust > 0:
                    perturbed_inputs = inputs + torch.randn_like(inputs) * self.adapter_robust_noise
                    perturbed_outputs = self._network(perturbed_inputs, test=False)
                    clean_features = outputs.get('student_features', outputs.get('features'))
                    perturbed_features = perturbed_outputs.get('student_features', perturbed_outputs.get('features'))
                    if clean_features is None or perturbed_features is None:
                        raise KeyError('network outputs must expose student_features or features')
                    clean_norm = F.normalize(clean_features, dim=-1)
                    perturbed_norm = F.normalize(perturbed_features, dim=-1)
                    loss_adapter_robust = F.mse_loss(perturbed_norm, clean_norm.detach())
                if self.paper_qkd and 'teacher_logits' in outputs:
                    # Distill only previously learned classes.  Including the
                    # current classes makes frozen teachers supervise logits for
                    # classes they never learned and directly conflicts with CE.
                    teacher_logits = outputs['teacher_logits'][:, :, :self._known_classes]
                    teacher_alpha = outputs['teacher_alpha']
                    loss_kd = self.task_interaction_kd(
                        outputs['student_logits'][:, :self._known_classes], teacher_logits, teacher_alpha
                    )
                    alpha = outputs['task_alpha']
                    if self.lambda_utility:
                        loss_utility, utility = utility_routing_loss(
                            alpha, outputs['utility_logits'][:, :, :self._total_classes],
                            targets, self.utility_temperature
                        )
                        diag = utility_sample_diagnostics(
                            utility, outputs['utility_logits'][:, :, :self._total_classes], targets
                        )
                        utility_max_sum += diag['target_max_sum']
                        utility_entropy_sum += diag['target_entropy_sum']
                        utility_gap_sum += diag['ce_gap_sum']
                        counts = torch.tensor(diag['target_selection_counts'])
                        utility_selection_counts = counts if utility_selection_counts is None else utility_selection_counts + counts
                        batch_utility = utility.sum(dim=0)
                        utility_sum = batch_utility if utility_sum is None else utility_sum + batch_utility
                        utility_count += utility.shape[0]
                    loss_sparse = sparsity_regularization(alpha, self.sparsity_mode)
                    batch_alpha_sum = alpha.detach().sum(dim=0)
                    alpha_sum = batch_alpha_sum if alpha_sum is None else alpha_sum + batch_alpha_sum
                    alpha_count += alpha.shape[0]
                    if self.lambda_route > 0 and 'task_scores' in outputs:
                        route_targets = torch.full(
                            (outputs['task_scores'].shape[0],),
                            self._cur_task,
                            dtype=torch.long,
                            device=outputs['task_scores'].device,
                        )
                        if self._cur_task >= outputs['task_scores'].shape[1]:
                            raise RuntimeError(
                                'supervised routing target is outside the task-score pool'
                            )
                        loss_route = F.cross_entropy(outputs['task_scores'], route_targets)
                loss = (
                    loss_ce
                    + self.lambda_kd * loss_kd
                    + self.lambda_sparse * loss_sparse
                    + self.lambda_utility * loss_utility
                    + self.lambda_route * loss_route
                    + self.lambda_adapter_robust * loss_adapter_robust
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss at task {self._cur_task}, epoch {epoch + 1}, step {i}: "
                        f"CE={loss_ce.item()}, KD={loss_kd.item()}. Training diverged; aborting "
                        f"(check learning rate / adapter scale)."
                    )
                torch.cuda.synchronize(self._device)
                t3 = time.time()
                epoch_component_times['loss_computation'] += (t3 - t2)

                # Backward
                t4 = time.time()
                optimizer.zero_grad()
                if self.lambda_utility and utility_count and getattr(self, 'epoch_diagnostics_callback', None) is not None:
                    params = [p for p in self._network.backbone.qgtm.parameters() if p.requires_grad]
                    grads = torch.autograd.grad(self.lambda_utility * loss_utility, params, retain_graph=True, allow_unused=True)
                    utility_grad_norm_sum += sum(g.detach().norm().item() ** 2 for g in grads if g is not None) ** 0.5
                    utility_grad_steps += 1
                loss.backward()
                if self.paper_qkd and hasattr(self._network.backbone, 'qgtm'):
                    squared_norm = 0.0
                    has_qgtm_grad = False
                    for parameter in self._network.backbone.qgtm.parameters():
                        if parameter.grad is not None:
                            squared_norm += parameter.grad.detach().norm().item() ** 2
                            has_qgtm_grad = True
                    if has_qgtm_grad:
                        qgtm_grad_norm_sum += squared_norm ** 0.5
                        qgtm_grad_steps += 1
                torch.cuda.synchronize(self._device)
                t5 = time.time()
                epoch_component_times['backward'] += (t5 - t4)

                # Optimizer Step
                t6 = time.time()
                optimizer.step()
                torch.cuda.synchronize(self._device)
                t7 = time.time()
                epoch_component_times['optimizer_step'] += (t7 - t6)

                losses += loss.item()
                ce_losses += loss_ce.item()
                kd_losses += loss_kd.item()
                sparse_losses += loss_sparse.item()
                utility_losses += loss_utility.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)
                samples_processed += inputs.size(0)

            if total == 0:
                raise RuntimeError(
                    f"Empty training loader for task {self._cur_task}: "
                    f"dataset_size={len(self.train_dataset)}, batches={len(train_loader)}"
                )

            # 记录每个epoch的组件时间
            for key in component_times:
                component_times[key].append(epoch_component_times[key])

            if scheduler:
                scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            epoch_end_time = time.time()
            epoch_time = epoch_end_time - epoch_start_time
            epoch_throughput = samples_processed / epoch_time

            epoch_times.append(epoch_time)
            epoch_throughputs.append(epoch_throughput)

            if getattr(self, 'epoch_diagnostics_callback', None) is not None:
                self.epoch_diagnostics_callback({
                    'task': int(self._cur_task), 'epoch': int(epoch + 1),
                    'samples': int(total), 'loss': float(losses / len(train_loader)),
                    'ce_loss': float(ce_losses / len(train_loader)),
                    'kd_loss': float(kd_losses / len(train_loader)),
                    'sparsity_loss': float(sparse_losses / len(train_loader)),
                    'utility_loss': float(utility_losses / len(train_loader)) if utility_count else None,
                    'utility_target_mean': (utility_sum / utility_count).cpu().tolist() if utility_count else None,
                    'utility_target_max_mean': utility_max_sum / utility_count if utility_count else None,
                    'utility_target_entropy_mean_nats': utility_entropy_sum / utility_count if utility_count else None,
                    'utility_target_selection_counts': utility_selection_counts.tolist() if utility_selection_counts is not None else None,
                    'utility_best_second_ce_gap_mean': utility_gap_sum / utility_count if utility_count else None,
                    'utility_weighted_qgtm_grad_norm_mean': utility_grad_norm_sum / utility_grad_steps if utility_grad_steps else None,
                    'utility_grad_steps': utility_grad_steps,
                    'alpha_mean': (alpha_sum / alpha_count).cpu().tolist() if alpha_count else None,
                    'qgtm_grad_norm_mean': qgtm_grad_norm_sum / qgtm_grad_steps if qgtm_grad_steps else None,
                    'qgtm_grad_steps': qgtm_grad_steps,
                })

            info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Time {:.2f}s, Throughput {:.2f} imgs/s".format(
                    self._cur_task,
                    epoch + 1,
                    epochs,
                    losses / len(train_loader),
                    train_acc,
                    epoch_time,
                    epoch_throughput,
                )
            if self.paper_qkd:
                info += " [CE {:.3f}, QKD {:.3f}, Sparse {:.3f}]".format(
                    ce_losses / len(train_loader),
                    kd_losses / len(train_loader),
                    sparse_losses / len(train_loader),
                )
                if alpha_sum is not None and alpha_count > 0:
                    alpha_mean = (alpha_sum / alpha_count).cpu().tolist()
                    mean_grad_norm = qgtm_grad_norm_sum / max(qgtm_grad_steps, 1)
                    info += " [Alpha_mean {}, QGTM_grad {:.3e}]".format(
                        [round(value, 4) for value in alpha_mean],
                        mean_grad_norm,
                    )
                if self.lambda_utility:
                    info += " [Utility {:.6f}, target_mean {}]".format(
                        utility_losses / len(train_loader),
                        [round(v, 4) for v in (utility_sum / utility_count).cpu().tolist()] if utility_count else [],
                    )

            prog_bar.set_description(info)

        logging.info(info)

        # 记录平均epoch性能
        avg_epoch_time = np.mean(epoch_times)
        avg_epoch_throughput = np.mean(epoch_throughputs)
        logging.info(f"[ADAPTER TRAINING] Avg Epoch Time: {avg_epoch_time:.2f}s, Avg Throughput: {avg_epoch_throughput:.2f} imgs/s")

        # ========== 组件级 Runtime Breakdown 统计 ==========
        logging.info("=" * 80)
        logging.info(f"[COMPONENT-LEVEL RUNTIME BREAKDOWN] Task {self._cur_task} - Adapter Training")
        logging.info("-" * 80)
        total_component_time = 0.0
        for component, times in component_times.items():
            avg_time = np.mean(times)
            total_component_time += avg_time
            logging.info(f"  {component:25s}: {avg_time:8.3f}s per epoch")

        logging.info("-" * 80)
        for component, times in component_times.items():
            avg_time = np.mean(times)
            percentage = (avg_time / total_component_time * 100) if total_component_time > 0 else 0
            logging.info(f"  {component:25s}: {percentage:6.2f}%")
        logging.info("=" * 80)

    def _extract_backbone_features(self, x):
        """提取backbone特征（使用第一个adapter）"""
        # 简化版本：直接通过当前backbone
        # 在实际实现中，这里应该调用backbone的无adapter版本
        return self._network.backbone.forward(x, test=False, quan=True)

    def _eval_cnn(self, loader):
        calc_task_acc = True

        if calc_task_acc:
            task_correct, task_acc, total = 0, 0, 0
        qgtm_correct = 0
        qgtm_total = 0
        qgtm_confusion = None
        qgtm_alpha_sums = None
        qgtm_task_counts = None
        self._network.eval()
        y_pred, y_true = [], []

        # ========== 性能统计：推理阶段 ==========
        # 准备性能测试数据
        warmup_iterations = 20
        test_iterations = 200
        batch_1_times = []
        batch_bs_times = []

        # 获取一个batch用于性能测试
        test_batch = None
        for _, (_, inputs, targets) in enumerate(loader):
            test_batch = inputs.to(self._device)
            break

        if test_batch is not None and self.args.get("benchmark_inference", True):
            # Warm-up (batch=1)
            single_input = test_batch[0:1]
            for _ in range(warmup_iterations):
                with torch.no_grad():
                    _ = self._network(single_input, test=True)

            # 测试 batch=1 的 latency
            torch.cuda.synchronize(self._device)
            for _ in range(test_iterations):
                start = time.time()
                with torch.no_grad():
                    _ = self._network(single_input, test=True)
                torch.cuda.synchronize(self._device)
                batch_1_times.append(time.time() - start)

            # Warm-up (batch=bs)
            for _ in range(warmup_iterations):
                with torch.no_grad():
                    _ = self._network(test_batch, test=True)

            # 测试 batch=bs 的 latency
            torch.cuda.synchronize(self._device)
            for _ in range(test_iterations):
                start = time.time()
                with torch.no_grad():
                    _ = self._network(test_batch, test=True)
                torch.cuda.synchronize(self._device)
                batch_bs_times.append(time.time() - start)

            # 计算统计量
            avg_latency_batch1 = np.mean(batch_1_times) * 1000  # ms
            avg_latency_batchbs = np.mean(batch_bs_times) * 1000  # ms
            throughput_batch1 = 1.0 / np.mean(batch_1_times)  # images/sec
            throughput_batchbs = test_batch.size(0) / np.mean(batch_bs_times)  # images/sec

            # 测量推理峰值显存
            torch.cuda.reset_peak_memory_stats(self._device)
            with torch.no_grad():
                _ = self._network(test_batch, test=True)
            peak_memory_inference = torch.cuda.max_memory_allocated(self._device) / (1024**3)  # GB

            # 记录推理性能统计
            logging.info("=" * 60)
            logging.info(f"[INFERENCE PERFORMANCE] Task {self._cur_task}")
            logging.info(f"  Latency (batch=1): {avg_latency_batch1:.3f} ms/image")
            logging.info(f"  Latency (batch={test_batch.size(0)}): {avg_latency_batchbs:.3f} ms/batch")
            logging.info(f"  Throughput (batch=1): {throughput_batch1:.2f} images/sec")
            logging.info(f"  Throughput (batch={test_batch.size(0)}): {throughput_batchbs:.2f} images/sec")
            logging.info(f"  Peak Memory (Inference): {peak_memory_inference:.3f} GB")
            logging.info("=" * 60)

        # 正常的评估流程
        with torch.no_grad():
            for _, (_, inputs, targets) in enumerate(loader):
                inputs = inputs.to(self._device)
                outputs = self._network(inputs, test=True)
                logits = outputs['logits']
                predicts = torch.topk(logits, k=self.topk, dim=1, largest=True, sorted=True)[1]
                y_pred.append(predicts.cpu().numpy())
                y_true.append(targets.cpu().numpy())
                if self.paper_qkd and 'predicted_tasks' in outputs:
                    true_task_ids = torch.where(
                        targets < self.init_cls,
                        torch.zeros_like(targets),
                        1 + (targets - self.init_cls) // self.inc,
                    ).long().to(self._device)
                    predicted_tasks = outputs['predicted_tasks']
                    num_seen_tasks = self._cur_task + 1
                    if qgtm_confusion is None:
                        qgtm_confusion = torch.zeros(
                            num_seen_tasks,
                            num_seen_tasks,
                            dtype=torch.long,
                            device=self._device,
                        )
                        qgtm_alpha_sums = torch.zeros(
                            num_seen_tasks,
                            num_seen_tasks,
                            device=self._device,
                        )
                        qgtm_task_counts = torch.zeros(
                            num_seen_tasks,
                            device=self._device,
                        )
                    qgtm_correct += (predicted_tasks == true_task_ids).sum().item()
                    qgtm_total += len(true_task_ids)
                    alpha = outputs['task_alpha']
                    for true_id in range(num_seen_tasks):
                        mask = true_task_ids == true_id
                        if mask.any():
                            qgtm_task_counts[true_id] += mask.sum()
                            qgtm_alpha_sums[true_id] += alpha[mask].sum(dim=0)
                            for predicted_id in range(num_seen_tasks):
                                qgtm_confusion[true_id, predicted_id] += (
                                    predicted_tasks[mask] == predicted_id
                                ).sum()
                if calc_task_acc:
                    task_ids = (targets - self.init_cls) // self.inc + 1
                    task_logits = torch.zeros(logits.shape).to(self._device)
                    for i, task_id in enumerate(task_ids):
                        if task_id == 0:
                            start_cls = 0
                            end_cls = self.init_cls
                        else:
                            start_cls = self.init_cls + (task_id-1)*self.inc
                            end_cls = self.init_cls + task_id*self.inc
                        task_logits[i, start_cls:end_cls] += logits[i, start_cls:end_cls]
                    # calculate the accuracy of task_id
                    pred_task_ids = (torch.max(logits, dim=1)[1] - self.init_cls) // self.inc + 1
                    task_correct += (pred_task_ids.cpu() == task_ids).sum()

                    pred_task_y = torch.max(task_logits, dim=1)[1]
                    task_acc += (pred_task_y.cpu() == targets).sum()
                    total += len(targets)



        if calc_task_acc:
            logging.info("Task correct: {}".format(tensor2numpy(task_correct) * 100 / total))
            logging.info("Task acc: {}".format(tensor2numpy(task_acc) * 100 / total))
        if self.paper_qkd and qgtm_total > 0:
            mean_alpha_by_task = qgtm_alpha_sums / qgtm_task_counts.clamp_min(1).unsqueeze(1)
            logging.info("QGTM routing accuracy: {:.2f}".format(
                100.0 * qgtm_correct / qgtm_total
            ))
            logging.info("QGTM routing confusion (rows=true, cols=pred):\n{}".format(
                qgtm_confusion.cpu().numpy()
            ))
            logging.info("QGTM mean alpha by true task:\n{}".format(
                mean_alpha_by_task.cpu().numpy()
            ))
        return np.concatenate(y_pred), np.concatenate(y_true)
    
    @torch.no_grad()
    def _logit_diagnostic(self):
        """Cross-task logit scale / task-selection diagnostic on the test set (logs LOGIT_DIAG)."""
        import json as _json
        from utils.logit_diag import compute_logit_diag

        net = self._network
        net.eval()
        ds = self.data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test")
        loader = DataLoader(ds, batch_size=self.batch_size * 3, shuffle=False, num_workers=self.num_workers)
        logits, ys = [], []
        for _, inputs, targets in loader:
            logits.append(net(inputs.to(self._device), test=True)["logits"].float().cpu())
            ys.append(targets)
        ranges = [self.get_cls_range(t) for t in range(self._cur_task + 1)]
        result = compute_logit_diag(torch.cat(logits), torch.cat(ys), ranges)
        logging.info("LOGIT_DIAG task {}: {}".format(self._cur_task, _json.dumps(result)))
        if self.args.get("save_logits", False):
            self._dump_logits(torch.cat(logits), torch.cat(ys), net)
        return result

    @torch.no_grad()
    def _mode_eval(self):
        """Evaluate the SAME trained adapters under different fusion/accumulation rules (logs MODE_EVAL).

        router_T / uniform_T : QKD's T-pass feature fusion with the learned router / uniform weights
        merged_uniform / merged_sum / merged_gn : ONE ViT pass with per-block merged adapters
        oracle : adapter of the TRUE task (test labels used: routing upper bound, diagnostic only)
        backbone_only : frozen ViT without any adapter (what the adapters add on top)
        Reports head accuracy (old/new) and classifier-free NCM accuracy for each rule.
        """
        import json as _json
        from backbone.merged_adapter import build_merged_ops

        net = self._network
        bb = net.backbone
        net.eval()
        total = self._total_classes
        known = self._known_classes
        default_modes = ["router_T", "uniform_T", "merged_uniform", "merged_sum", "merged_gn", "oracle", "backbone_only"]
        modes = self.args.get("mode_eval_modes", default_modes)

        def collect(source):
            ds = self.data_manager.get_dataset(np.arange(0, total), source=source, mode="test")
            loader = DataLoader(ds, batch_size=self.batch_size * 3, shuffle=False, num_workers=self.num_workers)
            fs, ls, ys = [], [], []
            for _, inputs, targets in loader:
                if getattr(bb, "oracle_mode", False):
                    bb.oracle_task_ids = torch.tensor([self._task_of_class(int(t)) for t in targets])
                out = net(inputs.to(self._device), test=True)
                fs.append(out["features"].float().cpu())
                ls.append(out["logits"].float().cpu()[:, :total])
                ys.append(targets)
            return torch.cat(fs), torch.cat(ls), torch.cat(ys)

        def _task_of_class(c):
            for t in range(self._cur_task + 1):
                lo, hi = self.get_cls_range(t)
                if lo <= c < hi:
                    return t
            return self._cur_task
        self._task_of_class = _task_of_class

        def split(pred, y):
            ok = pred == y
            old = y < known
            r = {"acc": 100.0 * ok.float().mean().item()}
            if old.any():
                r["old"] = 100.0 * ok[old].float().mean().item()
            if (~old).any():
                r["new"] = 100.0 * ok[~old].float().mean().item()
            return r

        orig_ctrl = getattr(bb, "routing_controller", None)
        results = {}
        for mode in modes:
            try:
                bb.merge_override = None
                if orig_ctrl is not None:
                    bb.routing_controller = orig_ctrl
                if mode == "uniform_T":
                    bb.routing_controller = "uniform"
                elif mode.startswith("merged_"):
                    bb.merge_override = build_merged_ops(bb.adapter_list, mode[len("merged_"):]).to(self._device)
                elif mode == "oracle":
                    bb.oracle_mode = True
                elif mode == "backbone_only":
                    bb.backbone_only_override = True
                elif mode != "router_T":
                    raise ValueError("unknown mode " + mode)
                trf, _, try_ = collect("train")
                tef, tel, tey = collect("test")
                res = {"head": split(tel.argmax(1), tey)}
                means = torch.stack([trf[try_ == c].mean(0) for c in range(total)])
                res["ncm"] = split(torch.cdist(tef, means).argmin(1), tey)
                results[mode] = {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in res.items()}
            except Exception as exc:
                results[mode] = {"error": repr(exc)}
            finally:
                bb.merge_override = None
                bb.oracle_mode = False
                bb.oracle_task_ids = None
                bb.backbone_only_override = False
                if orig_ctrl is not None:
                    bb.routing_controller = orig_ctrl
        results["_trained_with_routing_controller"] = orig_ctrl
        logging.info("MODE_EVAL task {}: {}".format(self._cur_task, _json.dumps(results)))
        return results

    @torch.no_grad()
    def _dump_logits(self, test_logits, test_y, net):
        """Offline-calibration data: all test logits, plus logits of the CURRENT task's own train data."""
        import os as _os
        lo, hi = self.get_cls_range(self._cur_task)
        ds = self.data_manager.get_dataset(np.arange(lo, hi), source="train", mode="test")
        loader = DataLoader(ds, batch_size=self.batch_size * 3, shuffle=False, num_workers=self.num_workers)
        tr, ty = [], []
        for _, inputs, targets in loader:
            tr.append(net(inputs.to(self._device), test=True)["logits"].float().cpu())
            ty.append(targets)
        out_dir = _os.path.join("logit_dump", self.args["prefix"])
        _os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(
            _os.path.join(out_dir, "task{}.npz".format(self._cur_task)),
            test_logits=test_logits.half().numpy(), test_y=test_y.numpy(),
            own_train_logits=torch.cat(tr).half().numpy(), own_train_y=torch.cat(ty).numpy(),
            ranges=np.array([self.get_cls_range(t) for t in range(self._cur_task + 1)]))
        logging.info("LOGIT_DUMP task {} saved to {}".format(self._cur_task, out_dir))

    @torch.no_grad()
    def _ncm_diagnostic(self):
        """Classifier-free feature-quality metric (nearest class mean, test-time pipeline).

        DIAGNOSTIC ONLY: prototypes of all seen classes are recomputed from their
        training images, which a strict class-incremental method may not revisit.
        It isolates adapter/feature quality from classifier calibration.
        """
        net = self._network
        net.eval()

        def feats(source, mode):
            ds = self.data_manager.get_dataset(np.arange(0, self._total_classes), source=source, mode=mode)
            loader = DataLoader(ds, batch_size=self.batch_size * 3, shuffle=False, num_workers=self.num_workers)
            xs, ys = [], []
            for _, inputs, targets in loader:
                xs.append(net(inputs.to(self._device), test=True)["features"].float().cpu())
                ys.append(targets)
            return torch.cat(xs), torch.cat(ys)

        train_x, train_y = feats("train", "test")
        test_x, test_y = feats("test", "test")
        means = torch.stack([train_x[train_y == c].mean(0) for c in range(self._total_classes)])
        pred = torch.cdist(test_x, means).argmin(1)
        correct = pred == test_y
        old = test_y < self._known_classes
        result = {"ncm_acc": 100.0 * correct.float().mean().item()}
        if old.any():
            result["ncm_old"] = 100.0 * correct[old].float().mean().item()
        if (~old).any():
            result["ncm_new"] = 100.0 * correct[~old].float().mean().item()
        logging.info("NCM_DIAG task {}: {}".format(self._cur_task, {k: round(v, 3) for k, v in result.items()}))
        return result

    @torch.no_grad()
    def _compute_mean(self, model):
        model.eval()
        for class_idx in range(self._known_classes, self._total_classes):
            data, targets, idx_dataset = self.data_manager.get_dataset(
                np.arange(class_idx, class_idx + 1),
                source="train",
                mode="test",
                ret_data=True,
            )
            idx_loader = DataLoader(
                idx_dataset, batch_size=self.batch_size*3, shuffle=False, num_workers=4
            )

            vectors = []
            for _, _inputs, _targets in idx_loader:
                # ca_stats_consistent=True: use the exact test-time pipeline (trained adapters only,
                # no freshly created identity adapter). Default False preserves earlier results.
                _vectors = model(_inputs.to(self._device), test=self.ca_stats_consistent)["features"]

                # 检查特征是否有效
                if torch.isnan(_vectors).any() or torch.isinf(_vectors).any():
                    logging.warning(f"[_compute_mean] Class {class_idx}: features contain NaN/Inf, skipping batch")
                    continue

                vectors.append(_vectors)

            if len(vectors) == 0:
                logging.error(f"[_compute_mean] Class {class_idx}: No valid features, cannot compute mean/cov")
                # 使用随机初始化作为fallback
                feature_dim = model.backbone.embed_dim
                self.cls_mean[class_idx] = torch.randn(feature_dim).to(self._device) * 0.01
                if self.args["ca_storage_efficient_method"] in ['covariance', 'variance']:
                    self.cls_cov[class_idx] = torch.eye(feature_dim).to(self._device)
                continue

            vectors = torch.cat(vectors, dim=0)

            if self.args["ca_storage_efficient_method"] == 'covariance':
                features_per_cls = vectors
                mean = features_per_cls.mean(dim=0)

                # 检查均值是否有效
                if torch.isnan(mean).any() or torch.isinf(mean).any():
                    logging.error(f"[_compute_mean] Class {class_idx}: computed mean contains NaN/Inf")
                    mean = torch.zeros_like(mean)

                self.cls_mean[class_idx] = mean.to(self._device)

                # 计算协方差并添加正则化
                try:
                    cov = torch.cov(features_per_cls.T) + (torch.eye(mean.shape[-1]) * 1e-3).to(self._device)

                    # 检查协方差是否有效
                    if torch.isnan(cov).any() or torch.isinf(cov).any():
                        logging.error(f"[_compute_mean] Class {class_idx}: computed cov contains NaN/Inf, using identity")
                        cov = torch.eye(mean.shape[-1]).to(self._device)

                    self.cls_cov[class_idx] = cov
                except Exception as e:
                    logging.error(f"[_compute_mean] Class {class_idx}: cov computation failed: {e}, using identity")
                    self.cls_cov[class_idx] = torch.eye(mean.shape[-1]).to(self._device)

            elif self.args["ca_storage_efficient_method"] == 'variance':
                features_per_cls = vectors
                mean = features_per_cls.mean(dim=0)

                # 检查均值是否有效
                if torch.isnan(mean).any() or torch.isinf(mean).any():
                    logging.error(f"[_compute_mean] Class {class_idx}: computed mean contains NaN/Inf")
                    mean = torch.zeros_like(mean)

                self.cls_mean[class_idx] = mean.to(self._device)

                # 计算方差并添加正则化
                try:
                    cov = torch.cov(features_per_cls.T) + (torch.eye(mean.shape[-1]) * 1e-3).to(self._device)
                    var = torch.diag(cov)

                    # 检查方差是否有效
                    if torch.isnan(var).any() or torch.isinf(var).any():
                        logging.error(f"[_compute_mean] Class {class_idx}: computed var contains NaN/Inf, using ones")
                        var = torch.ones(mean.shape[-1]).to(self._device)

                    self.cls_cov[class_idx] = var
                except Exception as e:
                    logging.error(f"[_compute_mean] Class {class_idx}: var computation failed: {e}, using ones")
                    self.cls_cov[class_idx] = torch.ones(mean.shape[-1]).to(self._device)

            elif self.args["ca_storage_efficient_method"] == 'multi-centroid':
                from sklearn.cluster import KMeans
                n_clusters = self.args["n_centroids"]  # 10
                features_per_cls = vectors.cpu().numpy()

                try:
                    kmeans = KMeans(n_clusters=n_clusters, n_init='auto', random_state=42)
                    kmeans.fit(features_per_cls)
                    cluster_labels = kmeans.labels_
                    cluster_means = []
                    cluster_vars = []

                    for i in range(n_clusters):
                        cluster_data = features_per_cls[cluster_labels == i]

                        if len(cluster_data) == 0:
                            logging.warning(f"[_compute_mean] Class {class_idx} cluster {i}: empty cluster, skipping")
                            continue

                        cluster_mean = torch.tensor(np.mean(cluster_data, axis=0), dtype=torch.float64).to(self._device)
                        cluster_var = torch.tensor(np.var(cluster_data, axis=0), dtype=torch.float64).to(self._device)

                        # 检查是否有效
                        if torch.isnan(cluster_mean).any() or torch.isinf(cluster_mean).any():
                            logging.warning(f"[_compute_mean] Class {class_idx} cluster {i}: mean contains NaN/Inf, skipping")
                            continue

                        if torch.isnan(cluster_var).any() or torch.isinf(cluster_var).any():
                            logging.warning(f"[_compute_mean] Class {class_idx} cluster {i}: var contains NaN/Inf, skipping")
                            continue

                        # 添加小的正则化项避免零方差
                        cluster_var = cluster_var + 1e-6

                        cluster_means.append(cluster_mean)
                        cluster_vars.append(cluster_var)

                    if len(cluster_means) == 0:
                        logging.error(f"[_compute_mean] Class {class_idx}: all clusters invalid, using fallback")
                        # Fallback: 使用整体均值和方差
                        cluster_means = [torch.tensor(np.mean(features_per_cls, axis=0), dtype=torch.float64).to(self._device)]
                        cluster_vars = [torch.tensor(np.var(features_per_cls, axis=0), dtype=torch.float64).to(self._device) + 1e-6]

                    self.cls_mean[class_idx] = cluster_means
                    self.cls_cov[class_idx] = cluster_vars

                except Exception as e:
                    logging.error(f"[_compute_mean] Class {class_idx}: clustering failed: {e}, using fallback")
                    # Fallback: 使用整体均值和方差
                    cluster_means = [torch.tensor(np.mean(features_per_cls, axis=0), dtype=torch.float64).to(self._device)]
                    cluster_vars = [torch.tensor(np.var(features_per_cls, axis=0), dtype=torch.float64).to(self._device) + 1e-6]
                    self.cls_mean[class_idx] = cluster_means
                    self.cls_cov[class_idx] = cluster_vars


    def _ca_trainable_params(self, model):
        """Parameters updated by classifier alignment.

        ca_head_only=False (default, keeps earlier results): every trainable parameter whose name has no
        'adapter' (this can include the QGTM router when it is trainable).
        ca_head_only=True: only the classifier head; adapters and router stay untouched (the alignment
        replay feeds pseudo-features through fc_only, so only the head can receive a meaningful gradient).
        """
        if not self.ca_head_only:
            return [p for n, p in model.named_parameters() if p.requires_grad and 'adapter' not in n]
        params = [p for n, p in model.named_parameters()
                  if p.requires_grad and (n.startswith('backbone.head.') or n.startswith('head.'))]
        if not params:
            raise RuntimeError("ca_head_only: no trainable head parameters found")
        return params

    def classifer_align(self, model):
        model.train()

        run_epochs = self.crct_epochs
        param_list = self._ca_trainable_params(model)
        network_params = [{'params': param_list, 'lr': self.ca_lr, 'weight_decay': self.weight_decay}]
        optimizer = optim.SGD(network_params, lr=self.ca_lr, momentum=0.9, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=run_epochs)

        # 记录分类器对齐的时间
        ca_epoch_times = []

        # ========== 组件级 Runtime Breakdown ==========
        kd_component_times = {
            'data_sampling': [],
            'forward': [],
            'kd_loss': [],
            'backward': [],
            'optimizer_step': []
        }

        prog_bar = tqdm(range(run_epochs))
        for epoch in prog_bar:
            epoch_start_time = time.time()

            # 每个epoch的组件时间累计
            epoch_kd_times = {
                'data_sampling': 0.0,
                'forward': 0.0,
                'kd_loss': 0.0,
                'backward': 0.0,
                'optimizer_step': 0.0
            }

            # Data Sampling (Knowledge Distillation)
            t0 = time.time()
            sampled_data = []
            sampled_label = []
            num_sampled_pcls = self.batch_size * 5

            if self.args["ca_storage_efficient_method"] in ['covariance', 'variance']:
                for class_idx in range(self._total_classes):
                    mean = self.cls_mean[class_idx].to(self._device)
                    cov = self.cls_cov[class_idx].to(self._device)

                    # 检查均值是否有效
                    if torch.isnan(mean).any() or torch.isinf(mean).any():
                        logging.warning(f"[CA] Class {class_idx}: mean contains NaN/Inf, skipping")
                        continue

                    if self.args["ca_storage_efficient_method"] == 'variance':
                        cov = torch.diag(cov)

                    # 检查协方差是否有效
                    if torch.isnan(cov).any() or torch.isinf(cov).any():
                        logging.warning(f"[CA] Class {class_idx}: cov contains NaN/Inf, skipping")
                        continue

                    # 添加正则化确保协方差矩阵正定
                    cov = cov + torch.eye(cov.shape[0]).to(self._device) * 1e-3

                    try:
                        m = MultivariateNormal(mean.float(), cov.float())
                        sampled_data_single = m.sample(sample_shape=(num_sampled_pcls,))

                        # 检查采样数据是否有效
                        if torch.isnan(sampled_data_single).any() or torch.isinf(sampled_data_single).any():
                            logging.warning(f"[CA] Class {class_idx}: sampled data contains NaN/Inf, skipping")
                            continue

                        sampled_data.append(sampled_data_single)
                        sampled_label.extend([class_idx] * num_sampled_pcls)
                    except Exception as e:
                        logging.warning(f"[CA] Class {class_idx}: sampling failed with error {e}, skipping")
                        continue

            elif self.args["ca_storage_efficient_method"] == 'multi-centroid':
                for class_idx in range(self._total_classes):
                    for cluster in range(len(self.cls_mean[class_idx])):
                        mean = self.cls_mean[class_idx][cluster]
                        var = self.cls_cov[class_idx][cluster]

                        # 检查均值和方差是否有效
                        if torch.isnan(mean).any() or torch.isinf(mean).any():
                            logging.warning(f"[CA] Class {class_idx} cluster {cluster}: mean contains NaN/Inf, skipping")
                            continue

                        if torch.isnan(var).any() or torch.isinf(var).any():
                            logging.warning(f"[CA] Class {class_idx} cluster {cluster}: var contains NaN/Inf, skipping")
                            continue

                        if var.mean() == 0:
                            continue

                        # 增强正则化
                        try:
                            m = MultivariateNormal(mean.float(), (torch.diag(var) + 1e-3 * torch.eye(mean.shape[0]).to(mean.device)).float())
                            sampled_data_single = m.sample(sample_shape=(num_sampled_pcls,))

                            # 检查采样数据是否有效
                            if torch.isnan(sampled_data_single).any() or torch.isinf(sampled_data_single).any():
                                logging.warning(f"[CA] Class {class_idx} cluster {cluster}: sampled data contains NaN/Inf, skipping")
                                continue

                            sampled_data.append(sampled_data_single)
                            sampled_label.extend([class_idx] * num_sampled_pcls)
                        except Exception as e:
                            logging.warning(f"[CA] Class {class_idx} cluster {cluster}: sampling failed with error {e}, skipping")
                            continue
            else:
                raise NotImplementedError

            # 检查是否有有效的采样数据
            if len(sampled_data) == 0:
                logging.warning(f"[CA] Epoch {epoch}: No valid sampled data, skipping this epoch")
                continue

            sampled_data = torch.cat(sampled_data, dim=0).float().to(self._device)
            sampled_label = torch.tensor(sampled_label).long().to(self._device)
            torch.cuda.synchronize(self._device)
            t1 = time.time()
            epoch_kd_times['data_sampling'] += (t1 - t0)

            if epoch == 0:
                print("sampled data shape: ", sampled_data.shape)

            inputs = sampled_data
            targets = sampled_label

            sf_indexes = torch.randperm(inputs.size(0))
            inputs = inputs[sf_indexes]
            targets = targets[sf_indexes]

            losses = 0.0
            correct, total = 0, 0
            num_valid_batches = 0

            # 动态计算batch数量
            num_batches = inputs.size(0) // num_sampled_pcls

            for _iter in range(num_batches):
                inp = inputs[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                tgt = targets[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]

                # 再次检查输入是否有效
                if torch.isnan(inp).any() or torch.isinf(inp).any():
                    logging.warning(f"[CA] Epoch {epoch} batch {_iter}: input contains NaN/Inf, skipping")
                    continue

                # Forward
                t2 = time.time()
                outputs = model(inp, fc_only=True)
                logits = outputs['logits'][:, :self._total_classes]
                torch.cuda.synchronize(self._device)
                t3 = time.time()
                epoch_kd_times['forward'] += (t3 - t2)

                # KD Loss Computation
                t4 = time.time()
                ce_loss = F.cross_entropy(logits, tgt)
                loss = ce_loss
                if self.lca_lambda > 0:
                    # Local Classifier Alignment: keep the classifier loss
                    # stable around each Gaussian feature sample.
                    local_scale = inp.detach().std(dim=0, unbiased=False).clamp_min(1e-6)
                    perturbed = inp + torch.randn_like(inp) * (self.lca_noise_scale * local_scale)
                    perturbed_logits = model(perturbed, fc_only=True)['logits'][:, :self._total_classes]
                    perturbed_ce = F.cross_entropy(perturbed_logits, tgt)
                    local_robustness = (perturbed_ce - ce_loss).abs()
                    loss = ce_loss + self.lca_lambda * local_robustness
                torch.cuda.synchronize(self._device)
                t5 = time.time()
                epoch_kd_times['kd_loss'] += (t5 - t4)

                # 检查loss是否有效
                if torch.isnan(loss) or torch.isinf(loss):
                    logging.warning(f"[CA] Epoch {epoch} batch {_iter}: loss is NaN/Inf, skipping")
                    continue

                _, preds = torch.max(logits, dim=1)

                correct += preds.eq(tgt.expand_as(preds)).cpu().sum()
                total += len(tgt)

                # Backward
                t6 = time.time()
                optimizer.zero_grad()
                loss.backward()
                # 添加梯度裁剪防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                torch.cuda.synchronize(self._device)
                t7 = time.time()
                epoch_kd_times['backward'] += (t7 - t6)

                # Optimizer Step
                t8 = time.time()
                optimizer.step()
                torch.cuda.synchronize(self._device)
                t9 = time.time()
                epoch_kd_times['optimizer_step'] += (t9 - t8)

                losses += loss.item()
                num_valid_batches += 1

            # 记录每个epoch的组件时间
            for key in kd_component_times:
                kd_component_times[key].append(epoch_kd_times[key])

            scheduler.step()

            epoch_end_time = time.time()
            epoch_time = epoch_end_time - epoch_start_time
            ca_epoch_times.append(epoch_time)

            # 避免除以0
            if num_valid_batches > 0 and total > 0:
                ca_acc = np.round(tensor2numpy(correct) * 100 / total, decimals=2)
                avg_loss = losses / num_valid_batches
            else:
                ca_acc = 0.0
                avg_loss = 0.0

            info = "Task {}, Epoch {}/{} => Loss {:.3f}, CA_accy {:.2f}, Time {:.2f}s".format(
                self._cur_task,
                epoch + 1,
                self.crct_epochs,
                avg_loss,
                ca_acc,
                epoch_time,
            )
            prog_bar.set_description(info)

        logging.info(info)

        # 记录平均分类器对齐性能
        if len(ca_epoch_times) > 0:
            avg_ca_epoch_time = np.mean(ca_epoch_times)
            logging.info(f"[CLASSIFIER ALIGNMENT] Avg Epoch Time: {avg_ca_epoch_time:.2f}s")

        # ========== 组件级 Runtime Breakdown 统计 ==========
        if len(ca_epoch_times) > 0:
            logging.info("=" * 80)
            logging.info(f"[COMPONENT-LEVEL RUNTIME BREAKDOWN] Task {self._cur_task} - KD Training")
            logging.info("-" * 80)
            total_kd_time = 0.0
            for component, times in kd_component_times.items():
                if len(times) > 0:
                    avg_time = np.mean(times)
                    total_kd_time += avg_time
                    logging.info(f"  {component:25s}: {avg_time:8.3f}s per epoch")

            logging.info("-" * 80)
            for component, times in kd_component_times.items():
                if len(times) > 0:
                    avg_time = np.mean(times)
                    percentage = (avg_time / total_kd_time * 100) if total_kd_time > 0 else 0
                    logging.info(f"  {component:25s}: {percentage:6.2f}%")
            logging.info("=" * 80)
