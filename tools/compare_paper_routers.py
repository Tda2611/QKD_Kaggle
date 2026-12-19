"""Train one paper-QKD adapter bank and evaluate three routers after each task."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backbone.paper_qkd import weighted_adapter_fusion
from models.quan_adapter import Learner
from trainer import _set_device, _set_random
from utils.data_manager import DataManager


def json_safe(value):
    """Convert runtime values such as torch.device into JSON values."""
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def append_diagnostic(path, record):
    """Write one complete JSON line and close the file after each epoch."""
    with Path(path).open('a', encoding='utf-8') as file:
        file.write(json.dumps(record, allow_nan=False) + '\n')


@torch.no_grad()
def fit_statistics(backbone, loader, device):
    total = None
    squares = None
    count = 0
    for _, images, _ in loader:
        features = backbone._features_from_embedded(backbone._embed_input(images.to(device)))
        total = features.sum(0) if total is None else total + features.sum(0)
        squares = features.square().sum(0) if squares is None else squares + features.square().sum(0)
        count += features.shape[0]
    if count < 2:
        raise ValueError('At least two training samples are required per task')
    mean = total / count
    variance = (squares / count - mean.square()).clamp_min(0)
    return mean, variance


def route_weights(features, means, variances, ridge=0.01, temperature=1.0):
    if ridge <= 0 or temperature <= 0:
        raise ValueError('ridge and temperature must be positive')
    distance = ((features[:, None, :] - means[None, :, :]).square() /
                (variances[None, :, :] + ridge)).mean(dim=-1)
    return torch.softmax(-distance / temperature, dim=-1)


@torch.no_grad()
def evaluate(backbone, loader, stats, device, num_classes, init_cls, increment, ridge, temperature, include_mahalanobis=True):
    backbone.eval()
    if include_mahalanobis:
        means, variances = (torch.stack([item[i] for item in stats]) for i in (0, 1))
    representations = backbone.task_representation_bank.get(len(stats))
    names = ('uniform', 'quantum', 'mahalanobis') if include_mahalanobis else ('uniform', 'quantum')
    results = {name: {'correct': 0, 'routing_correct': 0, 'count': 0,
                      'confusion': np.zeros((len(stats), len(stats)), dtype=np.int64),
                      'alpha_sum': np.zeros(len(stats)), 'entropy_sum': 0.0,
                      'max_alpha_sum': 0.0, 'hard_correct': 0,
                      'hard_changed': 0, 'fusion_changed': 0} for name in names}
    oracle = {'ce_correct': 0, 'any_correct': 0, 'ce_sum': 0.0,
              'selection_counts': np.zeros(len(stats), dtype=np.int64), 'count': 0}
    for _, images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        embedded = backbone._embed_input(images)
        if include_mahalanobis:
            raw = backbone._features_from_embedded(embedded)
        adapter_features = torch.stack([backbone._features_from_embedded(embedded, adapter)
                                        for adapter in backbone.adapter_list], dim=1)
        # Diagnostic upper bound only: uses the test label to select an adapter.
        adapter_logits = backbone.head(adapter_features)[:, :, :num_classes]
        log_probs = torch.log_softmax(adapter_logits, dim=-1)
        per_adapter_ce = -log_probs.gather(
            2, labels[:, None, None].expand(-1, len(stats), 1)
        ).squeeze(-1)
        selected = per_adapter_ce.argmin(dim=1)
        predictions = adapter_logits.argmax(dim=-1)
        oracle['ce_correct'] += (predictions.gather(1, selected[:, None]).squeeze(1) == labels).sum().item()
        oracle['any_correct'] += (predictions == labels[:, None]).any(dim=1).sum().item()
        oracle['ce_sum'] += per_adapter_ce.min(dim=1).values.sum().item()
        oracle['count'] += labels.numel()
        np.add.at(oracle['selection_counts'], selected.cpu().numpy(), 1)
        _, quantum = backbone.qgtm(adapter_features[:, 0], representations)
        weights = {'uniform': torch.full_like(quantum, 1 / len(stats)), 'quantum': quantum}
        if include_mahalanobis:
            weights['mahalanobis'] = route_weights(raw, means, variances, ridge, temperature)
        task_ids = torch.where(labels < init_cls, 0, 1 + (labels - init_cls) // increment)
        uniform_prediction = backbone.head(weighted_adapter_fusion(adapter_features, weights['uniform']))[:, :num_classes].argmax(-1)
        for name, alpha in weights.items():
            logits = backbone.head(weighted_adapter_fusion(adapter_features, alpha))[:, :num_classes]
            predicted_task = alpha.argmax(-1)
            record = results[name]
            prediction = logits.argmax(-1)
            record['correct'] += (prediction == labels).sum().item()
            record['fusion_changed'] += (prediction != uniform_prediction).sum().item()
            record['entropy_sum'] += (-(alpha * alpha.clamp_min(1e-12).log()).sum(-1)).sum().item()
            record['max_alpha_sum'] += alpha.max(-1).values.sum().item()
            if name != 'uniform':
                chosen = adapter_features[torch.arange(labels.shape[0], device=device), predicted_task]
                hard_prediction = backbone.head(chosen)[:, :num_classes].argmax(-1)
                record['hard_correct'] += (hard_prediction == labels).sum().item()
                record['hard_changed'] += (hard_prediction != prediction).sum().item()
            record['routing_correct'] += (predicted_task == task_ids).sum().item()
            record['count'] += labels.numel()
            record['alpha_sum'] += alpha.sum(0).cpu().numpy()
            np.add.at(record['confusion'], (task_ids.cpu().numpy(), predicted_task.cpu().numpy()), 1)
    output = {name: {'top1': 100 * r['correct'] / r['count'],
                   'routing_accuracy': 100 * r['routing_correct'] / r['count'] if name != 'uniform' else None,
                   'confusion': r['confusion'].tolist() if name != 'uniform' else None,
                   'mean_alpha': (r['alpha_sum'] / r['count']).tolist(), 'count': r['count'],
                   'mean_entropy_nats': r['entropy_sum'] / r['count'],
                   'mean_max_alpha': r['max_alpha_sum'] / r['count'],
                   'fusion_prediction_changed_vs_uniform_pct': 100 * r['fusion_changed'] / r['count'],
                   'argmax_top1': 100 * r['hard_correct'] / r['count'] if name != 'uniform' else None,
                   'argmax_prediction_changed_vs_fusion_pct': 100 * r['hard_changed'] / r['count'] if name != 'uniform' else None}
            for name, r in results.items()}
    output['oracle_diagnostic'] = {
        'uses_test_labels': True,
        # This is the utility-guided hard-selection diagnostic requested for
        # the routing ablation. It must never be reported as deployable
        # accuracy because the utility target uses the ground-truth label.
        'utility_oracle_top1': 100 * oracle['ce_correct'] / oracle['count'],
        'min_ce_adapter_top1': 100 * oracle['ce_correct'] / oracle['count'],
        'any_adapter_correct_top1': 100 * oracle['any_correct'] / oracle['count'],
        'min_ce_mean': oracle['ce_sum'] / oracle['count'],
        'selection_counts': oracle['selection_counts'].tolist(),
        'count': oracle['count'],
    }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='exps/cub/qkd_ablation_fused_quantum_3task.json')
    parser.add_argument('--output', default='results/router_comparison_3task.json')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--ridge', type=float, default=0.01)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--no-mahalanobis', action='store_true', help='Skip Gaussian statistics and Mahalanobis evaluation')
    parser.add_argument('--diagnostics', default=None, help='Epoch JSONL output; defaults to OUTPUT.training.jsonl')
    options = parser.parse_args()
    with open(options.config, encoding='utf-8') as file:
        args = json.load(file)
    if args.get('method_variant') != 'paper_qkd' or args.get('routing_controller') != 'quantum':
        raise ValueError('Use paper_qkd with quantum training to keep one shared adapter bank')
    if not args.get('pretrained'):
        raise ValueError('A pretrained backbone is required for this comparison')
    args['seed'] = args['seed'][0]
    _set_random(args['seed'])
    _set_device(args)
    manager = DataManager(args['dataset'], args['shuffle'], args['seed'], args['init_cls'], args['increment'], args)
    count = min(args.get('max_tasks_to_run', 3), manager.nb_tasks)
    args['nb_classes'], args['nb_tasks'] = manager.nb_classes, count
    model = Learner(args)
    diagnostics_path = Path(options.diagnostics or (options.output + '.training.jsonl'))
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    # Avoid mixing results from separate runs or silently overwriting diagnostics.
    with diagnostics_path.open('x', encoding='utf-8'):
        pass
    model.epoch_diagnostics_callback = lambda record: append_diagnostic(diagnostics_path, record)
    print('Epoch diagnostics:', diagnostics_path, flush=True)
    import models.quan_adapter as learner_module
    learner_module.num_workers = options.workers
    stats, stages = [], []
    for task in range(count):
        model.incremental_train(manager)
        backbone = model._network.backbone
        backbone.eval()
        if options.no_mahalanobis:
            stats.append(None)
        else:
            indices = np.arange(model._known_classes, model._total_classes)
            train = manager.get_dataset(indices, source='train', mode='test')
            stats.append(fit_statistics(backbone, DataLoader(train, batch_size=args['batch_size'], num_workers=options.workers), model._device))
        test = manager.get_dataset(np.arange(model._total_classes), source='test', mode='test')
        stage = evaluate(backbone, DataLoader(test, batch_size=args['batch_size'], num_workers=options.workers),
                         stats, model._device, model._total_classes, args['init_cls'], args['increment'], options.ridge, options.temperature, include_mahalanobis=not options.no_mahalanobis)
        stages.append(stage)
        print('Task', task, json.dumps(stage, ensure_ascii=False), flush=True)
        model.after_task()
        output = Path(options.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('w', encoding='utf-8') as file:
            json.dump({'config': json_safe(args), 'checkpoint': os.environ.get('QKD_WEIGHTS'),
                       'ridge': options.ridge, 'temperature': options.temperature,
                       'training_router': 'quantum', 'mahalanobis_enabled': not options.no_mahalanobis, 'stages': stages}, file, indent=2)


if __name__ == '__main__':
    main()
