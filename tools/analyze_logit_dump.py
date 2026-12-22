"""python tools/analyze_logit_dump.py <logit_dump_dir_of_one_run> [--out file.json]
Reads task{t}.npz files written with save_logits=true and compares offline calibrations (see utils/logit_calib.py)."""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logit_calib import compare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump_dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.dump_dir, "task*.npz")), key=lambda p: int(os.path.basename(p)[4:-4]))
    own = {}
    out = {}
    for f in files:
        d = np.load(f)
        t = int(os.path.basename(f)[4:-4])
        ranges = [tuple(r) for r in d["ranges"]]
        lo, hi = ranges[t]
        own[t] = d["own_train_logits"].astype(np.float32)[:, lo:hi]   # block t's own columns, own train data
        out[f"task{t}"] = compare(d["test_logits"].astype(np.float32), d["test_y"], ranges, [own[s] for s in range(t + 1)])
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
