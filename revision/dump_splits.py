"""Write the held-out validation split lists used by every run to results/splits/ (CPU only, no GPU).

The split is drawn by common.heldout_split(targets, val_per_class, split_seed=0): per class, a fixed random
subset of the TRAINING set is held out for model selection. It does not depend on the run seed, so one list per
(dataset, val_per_class) covers all runs. The test sets (CIFAR-10 test, Imagenette val, ImageNet val) are never
used for selection and are not split.

Each line holds the index into the training set (torchvision CIFAR10 order, or ImageFolder order = sorted class
folders, sorted file names) and, for the folder datasets, the file path relative to train/.

  python revision/dump_splits.py                 # reads dataset roots from results/runs/*/config.json
  python revision/dump_splits.py --root imagenet=/path/to/imagenet   # override a root
"""
import argparse
import glob
import json
import os

from torchvision import datasets

from common import heldout_split

KIT = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=os.path.join(KIT, "..", "results"))
    p.add_argument("--root", action="append", default=[], help="dataset=path, overrides the roots in the configs")
    a = p.parse_args()
    override = dict(r.split("=", 1) for r in a.root)

    roots = {}  # (dataset, val_per_class) -> candidate roots, newest configs first
    cfgs = sorted(glob.glob(os.path.join(a.results, "runs", "*", "config.json")), key=os.path.getmtime, reverse=True)
    for f in cfgs:
        c = json.load(open(f))
        if c.get("val_per_class") is None:
            continue
        roots.setdefault((c["dataset"], c["val_per_class"]), []).append(c["data_root"])

    out_dir = os.path.join(a.results, "splits")
    os.makedirs(out_dir, exist_ok=True)
    for (ds, vpc), cands in sorted(roots.items()):
        cands = [override[ds]] if ds in override else cands
        root = next((r for r in dict.fromkeys(cands) if os.path.isdir(r)), None)
        if root is None:
            print(f"SKIP {ds} (val_per_class {vpc}): none of the roots exists: {sorted(set(cands))}")
            continue
        if ds == "cifar10":
            base = datasets.CIFAR10(root=root, train=True, download=False)
            names = None
        else:
            base = datasets.ImageFolder(os.path.join(root, "train"))
            names = [os.path.relpath(s[0], os.path.join(root, "train")) for s in base.samples]
        _, val = heldout_split(base.targets, vpc)
        out = os.path.join(out_dir, f"{ds}_heldout_val_{vpc}_per_class.txt")
        with open(out, "w") as f:
            f.write(f"# {ds}: held-out validation split, {vpc} training images per class, split_seed 0\n")
            f.write(f"# {len(val)} of {len(base.targets)} training images; index into the training set"
                    + ("\tpath relative to train/\n" if names else "\n"))
            for i in val:
                f.write(f"{i}\t{names[i]}\n" if names else f"{i}\n")
        print(f"wrote {out} ({len(val)} images)")


if __name__ == "__main__":
    main()
