"""Generate the stage-1 (3-task screening) and stage-2 (10-task) config matrix.

Usage:  python tools/gen_screen_configs.py            # writes stage-1 configs to exps/cub
        python tools/gen_screen_configs.py --stage2 NAME1 [NAME2] [--seeds 1993 1994 1995]

All configs derive from exps/cub/quanta_supervised_route_lambda05_3task.json so that
dataset split, backbone, epochs, batch size and checkpoint stay identical.
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPS = os.path.join(ROOT, "exps", "cub")
BASE = os.path.join(EXPS, "quanta_supervised_route_lambda05_3task.json")


def variant(name, **over):
    return name, over


Q = dict(routing_controller="quantum")
U = dict(routing_controller="uniform")
NO_CA = dict(classifier_alignment=False)
CA = dict(classifier_alignment=True)
BOTTLE = dict(adapter_type="bottleneck", task_representation_mode="svd")

STAGE1 = [
    # lambda_route=0 controls, same code path as the supervised runs (functional representation)
    variant("quanta_functional_quantum_lambda0_noalign_3task", lambda_route=0.0, **Q, **NO_CA),
    variant("quanta_functional_uniform_noalign_3task", lambda_route=0.0, **U, **NO_CA),
    # no-alignment supervised routing (previously reported only in Markdown)
    variant("supervised_route_lambda02_no_alignment_3task", lambda_route=0.2, **Q, **NO_CA),
    variant("supervised_route_lambda05_no_alignment_3task", lambda_route=0.5, **Q, **NO_CA),
    variant("supervised_route_lambda10_no_alignment_3task", lambda_route=1.0, **Q, **NO_CA),
    # same-code bottleneck controls (uniform router, SVD representation)
    variant("bottleneck_uniform_align_3task", lambda_route=0.0, **U, **CA, **BOTTLE),
    variant("bottleneck_uniform_noalign_3task", lambda_route=0.0, **U, **NO_CA, **BOTTLE),
    # ca_stats_consistent diagnostics (test-time pipeline for CA statistics)
    variant("quanta_uniform_align_castats_3task", lambda_route=0.0, ca_stats_consistent=True, **U, **CA),
    variant("quanta_quantum_lambda05_align_castats_3task", lambda_route=0.5, ca_stats_consistent=True, **Q, **CA),
]


# Adapter-design screening: uniform router, no classifier alignment, NCM diagnostic on.
# (Routing is out of scope here; the point is feature/adapter quality.)
ADAPTER_BASE = dict(lambda_route=0.0, routing_controller="uniform", classifier_alignment=False,
                    log_ncm=True, adapter_type="quanta",
                    quanta_scale=0.1)
ADAPTER_VARIANTS = [
    ("base", {}),
    ("gelu", dict(quanta_nonlinearity="gelu")),
    ("gate", dict(quanta_input_gate=True)),
    ("warm", dict(adapter_warm_start="previous")),
]
# Further variants (learnable scale, layernorm-in, dims 4x16x12, combinations) are deferred
# until single-factor results exist; add them here when GPU budget allows.


def write(name, cfg):
    cfg = dict(cfg)
    cfg["prefix"] = name
    path = os.path.join(EXPS, name + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--night1", action="store_true", help="write the overnight batch (extra seeds, alignment controls)")
    ap.add_argument("--night2", action="store_true", help="write night-2 batch (gate seeds, alignment seeds)")
    ap.add_argument("--night3", action="store_true", help="logit-diagnostic reruns (seed 1993)")
    ap.add_argument("--night5", action="store_true", help="logit-dump runs (CUB in exps/cub, ImageNet-A in exps/ina)")
    ap.add_argument("--night7", action="store_true", help="fusion-rule evaluation (MODE_EVAL) on ImageNet-A, 5 tasks")
    ap.add_argument("--night11", action="store_true", help="ImageNet-R, 10 tasks: headonly / firstonly controls with classifier alignment (matches the QOrth report setup)")
    ap.add_argument("--night10", action="store_true", help="controls on ImageNet-A: headonly / firstonly with classifier alignment")
    ap.add_argument("--night9", action="store_true", help="classifier-alignment ablation on ImageNet-A: original CA stats (test=False) vs ca_stats_consistent")
    ap.add_argument("--night8", action="store_true", help="paper-exact router training (historical_only) with MODE_EVAL, ImageNet-A")
    ap.add_argument("--night4", action="store_true", help="ImageNet-A configs (exps/ina), 3-task, seed 1993")
    ap.add_argument("--adapter", action="store_true", help="write the adapter-design screening configs")
    ap.add_argument("--stage2", nargs="*", help="existing config names (without .json) to expand to 10 tasks")
    ap.add_argument("--seeds", nargs="*", type=int, default=[1993, 1994, 1995])
    a = ap.parse_args()
    if a.stage2 is not None:
        if not 1 <= len(a.stage2) <= 2:
            raise SystemExit("stage 2 allows at most 2 configurations")
        for name in a.stage2:
            with open(os.path.join(EXPS, name + ".json"), encoding="utf-8") as f:
                cfg = json.load(f)
            cfg.pop("max_tasks_to_run", None)
            for seed in a.seeds:
                cfg["seed"] = [seed]
                print(write(f"{name.replace('_3task', '')}_10task_s{seed}", cfg))
        return
    with open(BASE, encoding="utf-8") as f:
        base = json.load(f)
    if a.night4:
        out_dir = os.path.join(ROOT, "exps", "ina")
        os.makedirs(out_dir, exist_ok=True)
        pairs = [("adp_base_3task", "ina_base_3task"), ("adp_bottleneck_3task", "ina_bottleneck_3task"),
                 ("adp_base_align_castats_3task", "ina_base_align_castats_3task"),
                 ("adp_bottleneck_align_3task", "ina_bottleneck_align_3task"),
                 ("adp_base_smoke", "ina_base_smoke"), ("adp_bottleneck_smoke", "ina_bottleneck_smoke"),
                 ("adp_base_align_castats_smoke", "ina_base_align_castats_smoke"),
                 ("adp_bottleneck_align_smoke", "ina_bottleneck_align_smoke")]
        for src, name in pairs:
            with open(os.path.join(EXPS, src + ".json"), encoding="utf-8") as fh:
                cfg = json.load(fh)
            cfg.update(dataset="imageneta", prefix=name)
            path = os.path.join(out_dir, name + ".json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
                f.write("\n")
            print(path)
        return
    if a.night11:
        out_dir = os.path.join(ROOT, "exps", "inr")
        os.makedirs(out_dir, exist_ok=True)
        for suf, newsuf in (("3task", "10task"), ("smoke", "smoke")):
            with open(os.path.join(ROOT, "exps", "ina", f"ina_base_align_legacy_{suf}.json"), encoding="utf-8") as fh:
                src = json.load(fh)
            for mode in ("headonly", "firstonly"):
                cfg = dict(src)
                cfg.pop("max_tasks_to_run", None)
                if suf == "smoke":
                    cfg["max_tasks_to_run"] = 2
                name = f"inr_{mode}_align_{newsuf}"
                cfg.update(prefix=name, dataset="imagenetr", adaptation_mode=mode, seed=[1993])
                path = os.path.join(out_dir, name + ".json")
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2)
                    f.write("\n")
                print(path)
        return
    if a.night10:
        out_dir = os.path.join(ROOT, "exps", "ina")
        os.makedirs(out_dir, exist_ok=True)
        for suf in ("3task", "smoke"):
            with open(os.path.join(out_dir, f"ina_base_align_legacy_{suf}.json"), encoding="utf-8") as fh:
                src = json.load(fh)
            for mode in ("headonly", "firstonly"):
                for seed in ([1993, 1994] if suf == "3task" else [1993]):
                    cfg = dict(src)
                    tag = f"_s{seed}" if seed != 1993 else ""
                    name = f"ina_{mode}_align_{suf}{tag}"
                    cfg.update(prefix=name, adaptation_mode=mode, seed=[seed])
                    path = os.path.join(out_dir, name + ".json")
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(cfg, f, indent=2)
                        f.write("\n")
                    print(path)
        return
    if a.night9:
        out_dir = os.path.join(ROOT, "exps", "ina")
        os.makedirs(out_dir, exist_ok=True)
        # legacy = original QKD alignment (class statistics from the train-time pipeline, ca_stats_consistent=False)
        for src_suffix, name_suffix in (("3task", "3task"), ("smoke", "smoke")):
            with open(os.path.join(out_dir, f"ina_base_align_castats_{src_suffix}.json"), encoding="utf-8") as fh:
                src = json.load(fh)
            for kind, flag in (("legacy", False), ("castats", True)):
                for seed in ([1993, 1994] if src_suffix == "3task" else [1993]):
                    if kind == "castats" and seed == 1993:
                        continue                      # exists already (night 4/6)
                    cfg = dict(src)
                    tag = f"_s{seed}" if seed != 1993 else ""
                    name = f"ina_base_align_{kind}_{name_suffix}{tag}"
                    cfg.update(prefix=name, ca_stats_consistent=flag, seed=[seed], log_mode_eval=False)
                    path = os.path.join(out_dir, name + ".json")
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(cfg, f, indent=2)
                        f.write("\n")
                    print(path)
        return
    if a.night8:
        out_dir = os.path.join(ROOT, "exps", "ina")
        os.makedirs(out_dir, exist_ok=True)
        for src_suffix, name_suffix, over in (("3task", "5task", {"max_tasks_to_run": 5}), ("smoke", "smoke", {})):
            with open(os.path.join(EXPS, f"adp_base_{src_suffix}.json"), encoding="utf-8") as fh:
                cfg = json.load(fh)
            name = f"ina_base_histonly_modeeval_{name_suffix}"
            cfg.update(prefix=name, dataset="imageneta", log_mode_eval=True, routing_controller="quantum",
                       training_routing="historical_only", **over)
            path = os.path.join(out_dir, name + ".json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
                f.write("\n")
            print(path)
        return
    if a.night7:
        out_dir = os.path.join(ROOT, "exps", "ina")
        os.makedirs(out_dir, exist_ok=True)
        # NOTE: every earlier adapter run used routing_controller=uniform (QGTM never trained).
        # base_quantum trains the real QGTM router so that `router_T` in MODE_EVAL is a genuine router.
        for kind, src_kind, extra in (("base_quantum", "base", {"routing_controller": "quantum"}),
                                      ("base", "base", {}), ("base_align_castats", "base_align_castats", {})):
            for src_suffix, name_suffix, over in (("3task", "5task", {"max_tasks_to_run": 5}), ("smoke", "smoke", {})):
                with open(os.path.join(EXPS, f"adp_{src_kind}_{src_suffix}.json"), encoding="utf-8") as fh:
                    cfg = json.load(fh)
                name = f"ina_{kind}_modeeval_{name_suffix}"
                cfg.update(prefix=name, dataset="imageneta", log_mode_eval=True, **extra, **over)
                path = os.path.join(out_dir, name + ".json")
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2)
                    f.write("\n")
                print(path)
        return
    if a.night5:
        for sub, dataset, tag in (("cub", None, "adp"), ("ina", "imageneta", "ina")):
            out_dir = os.path.join(ROOT, "exps", sub)
            os.makedirs(out_dir, exist_ok=True)
            for kind, srcs in (("base", ("adp_base_3task", "adp_base_smoke")),
                               ("bottleneck", ("adp_bottleneck_3task", "adp_bottleneck_smoke")),
                               ("base_align_castats", ("adp_base_align_castats_3task", "adp_base_align_castats_smoke"))):
                for src, suffix in zip(srcs, ("3task", "smoke")):
                    with open(os.path.join(EXPS, src + ".json"), encoding="utf-8") as fh:
                        cfg = json.load(fh)
                    name = f"{tag}_{kind}_logitdump_{suffix}"
                    cfg.update(prefix=name, log_logit_diag=True, save_logits=True)
                    if dataset:
                        cfg["dataset"] = dataset
                    path = os.path.join(out_dir, name + ".json")
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(cfg, f, indent=2)
                        f.write("\n")
                    print(path)
        return
    if a.night3:
        def d3(src, name, **over):
            with open(os.path.join(EXPS, src + ".json"), encoding="utf-8") as fh:
                cfg = json.load(fh)
            cfg.update(over)
            print(write(name, cfg))
        for src, tag in (("adp_base", "adp_base"), ("adp_bottleneck", "adp_bottleneck"), ("adp_base_align_castats", "adp_base_align_castats")):
            d3(src + "_3task", tag + "_logitdiag_3task", log_logit_diag=True)
        d3("adp_base_smoke", "adp_base_logitdiag_smoke", log_logit_diag=True)
        d3("adp_bottleneck_smoke", "adp_bottleneck_logitdiag_smoke", log_logit_diag=True)
        d3("adp_base_align_castats_smoke", "adp_base_align_castats_logitdiag_smoke", log_logit_diag=True)
        return
    if a.night2:
        def derive2(src, name, **over):
            with open(os.path.join(EXPS, src + ".json"), encoding="utf-8") as fh:
                cfg = json.load(fh)
            cfg.update(over)
            print(write(name, cfg))
        for seed in (1994, 1995):
            derive2("adp_gate_3task", f"adp_gate_3task_s{seed}", seed=[seed])
            derive2("adp_base_align_castats_3task", f"adp_base_align_castats_3task_s{seed}", seed=[seed])
            derive2("adp_bottleneck_align_3task", f"adp_bottleneck_align_3task_s{seed}", seed=[seed])
        derive2("adp_gate_3task", "adp_gate_align_castats_3task", classifier_alignment=True, ca_stats_consistent=True)
        derive2("adp_gate_smoke", "adp_gate_align_castats_smoke", classifier_alignment=True, ca_stats_consistent=True)
        derive2("adp_bottleneck_smoke", "adp_bottleneck_align_smoke", classifier_alignment=True)
        return
    if a.night1:
        def derive(src, name, **over):
            with open(os.path.join(EXPS, src + ".json"), encoding="utf-8") as fh:
                cfg = json.load(fh)
            cfg.update(over)
            print(write(name, cfg))
        for seed in (1994, 1995):  # replicate the two reference adapters on new seeds
            derive("adp_base_3task", f"adp_base_3task_s{seed}", seed=[seed])
            derive("adp_bottleneck_3task", f"adp_bottleneck_3task_s{seed}", seed=[seed])
        # same protocol but WITH classifier alignment (tests whether the QuanTA/bottleneck gap vanishes)
        derive("adp_base_3task", "adp_base_align_3task", classifier_alignment=True)
        derive("adp_bottleneck_3task", "adp_bottleneck_align_3task", classifier_alignment=True)
        # alignment statistics computed with the exact test-time pipeline (ca_stats_consistent)
        derive("adp_base_3task", "adp_base_align_castats_3task", classifier_alignment=True, ca_stats_consistent=True)
        # smoke tests exercising both alignment code paths
        derive("adp_base_smoke", "adp_base_align_smoke", classifier_alignment=True)
        derive("adp_base_smoke", "adp_base_align_castats_smoke", classifier_alignment=True, ca_stats_consistent=True)
        return
    if a.adapter:
        for tag, over in ADAPTER_VARIANTS:
            cfg = dict(base)
            cfg.update(ADAPTER_BASE)
            cfg.update(over)
            print(write(f"adp_{tag}_3task", cfg))
            if tag != "base":  # each variant smoke-tests its own code path
                smoke = dict(cfg, epochs=1, max_tasks_to_run=2, crct_epochs=1)
                print(write(f"adp_{tag}_smoke", smoke))
        cfg = dict(base)
        cfg.update(ADAPTER_BASE, adapter_type="bottleneck", task_representation_mode="svd")
        print(write("adp_bottleneck_3task", cfg))
        cfg = dict(base)
        cfg.update(ADAPTER_BASE, adapter_type="bottleneck", task_representation_mode="svd",
                   epochs=1, max_tasks_to_run=2, crct_epochs=1)
        print(write("adp_bottleneck_smoke", cfg))
        # Smoke test: 2 tasks x 1 epoch, tiny alignment budget; verifies data, weights, CUDA, adapter class.
        cfg = dict(base)
        cfg.update(ADAPTER_BASE, epochs=1, max_tasks_to_run=2, crct_epochs=1)
        print(write("adp_base_smoke", cfg))
        return
    for name, over in STAGE1:
        cfg = dict(base)
        cfg.update(over)
        print(write(name, cfg))


if __name__ == "__main__":
    main()
