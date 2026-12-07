"""Validation-derived static encoder mask for Xu et al. gate runs trained before the third revision.

The second revision derived the static mask of the input-dependent gate from the test images (Reviewers 1-3).
For every run given, this script evaluates the trained gate on the held-out VALIDATION split (the same split as
in training, never the test set), keeps the channels that are on for more than half of the validation images,
and writes runs/<id>/mask_val.json. rate_accuracy.py then uses this mask for the encoder tables.
The old test-derived mask is compared with the new one (Jaccard index), so the change can be reported.
  python revision/xu_val_mask.py --runs runs/cifar10_*xugate*
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from common import build_datasets, load_run, write_json


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data_root", default=None, help="overrides the data_root saved in config.json")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for r in a.runs:
        if not os.path.exists(os.path.join(r, "result.json")):
            continue
        model, cfg, res = load_run(r, dev)
        if cfg["mode"] != "xugate":
            continue
        _, val_set, _ = build_datasets(cfg["dataset"], a.data_root or cfg["data_root"], cfg["val_per_class"])
        loader = DataLoader(val_set, a.batch_size, shuffle=False, num_workers=a.workers)
        model.gate.reset_stats()
        correct = n = 0
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits, _ = model(x)
            correct += (logits.argmax(1) == y).sum().item(); n += y.numel()
        probs, binary, _ = model.mask_state()
        new = [int(v) for v in binary.tolist()]
        old = [int(v > 0.5) for v in res["mask_binary"]]
        inter = sum(o and w for o, w in zip(old, new)); union = sum(o or w for o, w in zip(old, new))
        out = {"run_id": res["run_id"], "n_val_images": n, "val_acc_recomputed": 100.0 * correct / n,
               "val_acc_logged": res["val_acc"], "mask_probs_val": probs.tolist(), "mask_binary_val": new,
               "static_mask_bands_val": sum(new), "static_mask_bands_test_old": sum(old),
               "active_per_image_val": float(probs.sum()), "jaccard_val_vs_test_mask": inter / max(union, 1),
               "identical_to_test_mask": new == old}
        write_json(os.path.join(r, "mask_val.json"), out)
        print(f"{res['run_id']}: validation mask {sum(new)} bands, old test mask {sum(old)} bands, "
              f"Jaccard {out['jaccard_val_vs_test_mask']:.3f}, identical {out['identical_to_test_mask']}", flush=True)


if __name__ == "__main__":
    main()
