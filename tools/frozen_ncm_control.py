"""Frozen ViT-B/16 IN21K + class prototypes (SimpleCIL-style control). No training.

Uses the same DataManager (same class order for the same seed) as the real runs, so stage-t numbers are
directly comparable with NCM_DIAG of the adapter runs.
    python tools/frozen_ncm_control.py --dataset imageneta --init-cls 20 --inc 20 --seed 1993 --out out.json
Needs QKD_DATA_ROOT and QKD_WEIGHTS in the environment.
"""
import argparse
import json
import os
import sys

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backbone.vit_quan_adapter import _load_checkpoint_state  # noqa: E402
from utils.data_manager import DataManager  # noqa: E402
from utils.ncm_control import ncm_stages  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--init-cls", type=int, default=20)
    ap.add_argument("--inc", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1993)
    ap.add_argument("--max-tasks", type=int, default=0, help="0 = report all stages")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-pretrained", action="store_true", help="tests only")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model("vit_base_patch16_224_in21k", pretrained=False, num_classes=0)
    if not a.no_pretrained:
        state = _load_checkpoint_state(os.environ["QKD_WEIGHTS"])
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad = [k for k in missing if not k.startswith(("head", "fc_norm"))]
        assert not bad, f"checkpoint missing backbone keys: {bad[:5]}"
        print("loaded checkpoint; ignored (head etc.) unexpected keys:", len(unexpected))
    model.eval().to(dev)

    dm = DataManager(a.dataset, True, a.seed, a.init_cls, a.inc, {"model_name": "frozen_control", "dataset": a.dataset})
    total = dm.nb_classes

    @torch.no_grad()
    def feats(source):
        ds = dm.get_dataset(np.arange(0, total), source=source, mode="test")
        xs, ys = [], []
        for _, x, y in DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=2):
            xs.append(model(x.to(dev)).float().cpu())
            ys.append(y)
        return torch.cat(xs), torch.cat(ys)

    tr_x, tr_y = feats("train")
    te_x, te_y = feats("test")
    res = ncm_stages(tr_x, tr_y, te_x, te_y, a.init_cls, a.inc, a.max_tasks or None)
    res.update(dataset=a.dataset, seed=a.seed, init_cls=a.init_cls, inc=a.inc, n_train=len(tr_y), n_test=len(te_y),
               first3_avg_cosine=round(float(np.mean(res["cosine"][:3])), 3),
               first3_avg_l2=round(float(np.mean(res["l2"][:3])), 3))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
