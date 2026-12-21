"""Reproducibility header for each task: adapter type, parameter counts, config, commit, seed."""
import json
import logging
import os
import subprocess


def git_commit():
    override = os.environ.get("QKD_GIT_COMMIT")
    if override:
        return override
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                                      stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--", "*.py"],
                                        cwd=root, stderr=subprocess.DEVNULL).decode().strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def collect_run_info(args, backbone):
    """Count parameters from the live model; adapter_type is the *instantiated* class, not the config."""
    cur = backbone.cur_adapter
    adapter_params = sum(p.numel() for p in cur.parameters())
    stored = sum(p.numel() for p in backbone.adapter_list.parameters())
    adapter_ids = {id(p) for p in cur.parameters()} | {id(p) for p in backbone.adapter_list.parameters()}
    total = sum(p.numel() for p in backbone.parameters())
    trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    backbone_params = sum(p.numel() for p in backbone.parameters() if id(p) not in adapter_ids)
    return {
        "adapter_type_config": args.get("adapter_type", "bottleneck"),
        "adapter_class": type(cur[0]).__name__,
        "adapter_params_current": adapter_params,
        "adapter_params_stored_previous": stored,
        "backbone_params": backbone_params,
        "all_params": total,
        "trainable_params": trainable,
        "config_path": str(args.get("config", "unknown")).replace("\\", "/"),
        "git_commit": git_commit(),
        "seed": args.get("seed"),
        "task": None,
    }


def log_run_info(args, backbone, task):
    info = collect_run_info(args, backbone)
    info["task"] = int(task)
    expected = {"quanta": "QuanTAAdapter", "bottleneck": "Adapter"}.get(info["adapter_type_config"])
    if expected is not None and info["adapter_class"] != expected:
        raise RuntimeError(
            f"adapter_type={info['adapter_type_config']!r} but the model instantiated "
            f"{info['adapter_class']}; refusing to train a mislabeled run"
        )
    logging.info("[RUN_INFO] " + json.dumps(info, sort_keys=True))
    return info
