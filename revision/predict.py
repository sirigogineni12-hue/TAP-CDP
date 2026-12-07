"""Per-image test predictions of runs trained before the third revision (paired tests, Reviewer 1 question 7).

Runs trained with the current train_eval.py already save runs/<id>/test_preds.npz. For older runs this script
re-evaluates the saved final model on the same test set (same transform, bf16 autocast as in training) and
writes test_preds.npz with the predicted and true class of every image, plus the recomputed accuracy, which
must agree with result.json (a mismatch above 0.1 points is reported).
  python revision/predict.py --runs runs/imagenet_resnet50_*
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import NUM_CLASSES, PixelClassifier, build_datasets, load_run


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--data_root", default=None, help="overrides the data_root saved in config.json")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for r in a.runs:
        out = os.path.join(r, "test_preds.npz")
        if os.path.exists(out) or not os.path.exists(os.path.join(r, "result.json")):
            continue
        with open(os.path.join(r, "config.json")) as f:
            cfg = json.load(f)
        with open(os.path.join(r, "result.json")) as f:
            res = json.load(f)
        if os.path.exists(os.path.join(r, "last.pt")):
            model, cfg, res = load_run(r, dev)
        elif cfg["mode"] == "pixel" and cfg["epochs"] == 0:   # published torchvision weights
            model = PixelClassifier(cfg["backbone"], NUM_CLASSES[cfg["dataset"]], pretrained=True).to(dev).eval()
        else:
            print(f"skipping {r}: no checkpoint", flush=True)
            continue
        _, _, test_set = build_datasets(cfg["dataset"], a.data_root or cfg["data_root"], cfg["val_per_class"],
                                        cfg.get("test_jpeg_quality"))
        loader = DataLoader(test_set, a.batch_size, shuffle=False, num_workers=a.workers, pin_memory=True)
        preds, targets = [], []
        for x, y in loader:
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits, _ = model(x.to(dev, non_blocking=True))
            preds.append(logits.argmax(1).cpu()); targets.append(y)
        pred = torch.cat(preds).numpy().astype(np.int16)
        target = torch.cat(targets).numpy().astype(np.int16)
        acc = 100.0 * float((pred == target).mean())
        np.savez_compressed(out, pred=pred, target=target)
        flag = "" if abs(acc - res["test_acc"]) <= 0.1 else "  <-- differs from result.json"
        print(f"{res['run_id']}: recomputed test acc {acc:.3f}% (result.json {res['test_acc']:.3f}%){flag}", flush=True)


if __name__ == "__main__":
    main()
