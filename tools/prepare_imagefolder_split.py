"""Prepare an ImageFolder train/test layout (symlinks) for ImageNet-A / ImageNet-R style datasets.

Kaggle copies of ImageNet-A / ImageNet-R are usually 200 class folders (n########) with no split.  The repo
expects <QKD_DATA_ROOT>/<name>/{train,test}/<class>/*.jpg.  This builds that with a deterministic per-class
80/20 split (seed 0).  NOTE: this is NOT the official split used by published papers, so absolute numbers can
differ slightly from papers; comparisons between methods run on this same split remain valid.
"""
import argparse
import os
import random
import re
import shutil

WNID = re.compile(r"^n\d{8}$")
IMG_EXT = (".jpg", ".jpeg", ".png", ".JPEG", ".JPG", ".PNG")


def find_class_roots(search, min_classes=190):
    """Directories that directly contain >= min_classes WNID class folders."""
    roots = []
    for root, dirs, _ in os.walk(search):
        if sum(1 for d in dirs if WNID.match(d)) >= min_classes:
            roots.append(root)
    return sorted(roots)


def _link(src, dst):
    try:
        os.symlink(src, dst)
    except (OSError, NotImplementedError):  # e.g. Windows without privileges (tests only)
        shutil.copyfile(src, dst)


def _images(folder):
    return sorted(f for f in os.listdir(folder) if f.endswith(IMG_EXT))


def prepare(search, dst, seed=0, test_frac=0.2, min_classes=190):
    roots = find_class_roots(search, min_classes)
    by_name = {os.path.basename(r): r for r in roots}
    pairs = {}
    if "train" in by_name and "test" in by_name and os.path.dirname(by_name["train"]) == os.path.dirname(by_name["test"]):
        # dataset already ships a split: reuse it
        mode = "existing"
        for split in ("train", "test"):
            for c in sorted(d for d in os.listdir(by_name[split]) if WNID.match(d)):
                pairs.setdefault(c, {})[split] = [os.path.join(by_name[split], c, f)
                                                  for f in _images(os.path.join(by_name[split], c))]
    else:
        if len(roots) != 1:
            raise RuntimeError(f"expected exactly one folder with >= {min_classes} class folders under {search}, found {roots}")
        mode = "random_split"
        for c in sorted(d for d in os.listdir(roots[0]) if WNID.match(d)):
            files = [os.path.join(roots[0], c, f) for f in _images(os.path.join(roots[0], c))]
            random.Random(f"{seed}-{c}").shuffle(files)
            n_test = max(1, round(len(files) * test_frac))
            pairs[c] = {"test": files[:n_test], "train": files[n_test:]}
    counts = {"train": 0, "test": 0}
    for c, d in pairs.items():
        for split in ("train", "test"):
            out = os.path.join(dst, split, c)
            os.makedirs(out, exist_ok=True)
            for p in d.get(split, []):
                target = os.path.join(out, os.path.basename(p))
                if not os.path.lexists(target):
                    _link(p, target)
            counts[split] += len(d.get(split, []))
    return {"mode": mode, "classes": len(pairs), **counts}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(prepare(a.search, a.dst, a.seed))
