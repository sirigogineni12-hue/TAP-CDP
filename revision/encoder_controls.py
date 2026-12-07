"""Encoder controls (third revision: Reviewer 2 comments 2, 4 and 5; Reviewer 3; Reviewer 1 question 8).

Every test image (resize 256, centre crop 224) is encoded under each FILE CONDITION at each quality Q:
  std420          standard libjpeg tables, 4:2:0 (the files of the RGB baseline in the second revision)
  std444          standard libjpeg tables, 4:4:4 (the files of the DCT models without encoder masking)
  mask444_shared  low-frequency mask (k = --mask_k) in the tables, one chroma table masked by the union of the
                  Cb and Cr masks, 4:4:4 (the encoder of the second revision)
  mask444_sep     the same with separate Cb and Cr tables (exact per-component masking)
  mask420         the mask in separate tables, 4:2:0 (chroma mask mapped by rate_accuracy.chroma_mask_420)
  own444_sep      learned masks (budgeted TACS etc.): each model's own mask, separate Cb/Cr tables, 4:4:4
Every model is evaluated on the same files:
  pixel models : decoded RGB (Pillow / libjpeg-turbo with its default chroma upsampling)
  DCT models   : pixel path (decoded RGB -> block DCT on the GPU) and bitstream path (coefficients read,
                 dequantized and rearranged in C, bitstream.coefficient_planes). For 4:2:0 files the bitstream
                 path maps the subsampled chroma coefficients to the 4:4:4 layout in the DCT domain
                 (bitstream.upsample_chroma_dct, exact nearest-neighbour upsampling), so models trained on
                 4:4:4 input read 4:2:0 files without retraining.
Reported per (model, condition, Q, path): accuracy, whole-file bits per pixel 8 * bytes / (224 * 224) (the
single bpp definition of the third revision) and scan-only bpp, and the agreement of the predicted class between
the two paths. Per-image correctness is saved as packed bits for paired tests.
Per condition and Q: the quantization tables read back from a file; for 4:4:4 files, in the bands EXCLUDED by
the mask, the fraction of non-zero quantized coefficients and the share of AC energy, separately for Y, Cb, Cr
(computed for std444 files too, as the reference without masking).
For std444 and mask444_sep at Q = 50 and 90: discrepancy between the coefficients read from the file and the
block DCT of the decoded pixels, per band, raw and after division by the training std, also with std floors,
on the first --discrepancy_images images.
Output: <out>.json and <out>_correct.npz
"""
import argparse
import io
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

import bitstream as bs
from common import MEAN, NUM_CLASSES, STD, PixelClassifier, env_info, fixed_mask, load_run, write_json
from rate_accuracy import encoder_tables, scan_bytes

CONDITIONS = {   # name: (uses a mask, chroma tables, subsampling)
    "std420": (False, "shared", 2),
    "std444": (False, "shared", 0),
    "mask444_shared": (True, "shared", 0),
    "mask444_sep": (True, "separate", 0),
    "mask420": (True, "separate", 2),
    "own444_sep": (True, "separate", 0),
}
FLOORS = [1.0, 4.0, 16.0]


class Files(Dataset):
    def __init__(self, base, dataset, qtables, subsampling, stats_mask):
        self.base, self.qtables, self.subsampling = base, qtables, subsampling
        self.crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
        self.to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN[dataset], STD[dataset])])
        self.excl = None if stats_mask is None else (np.asarray(stats_mask) < 0.5)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, target = self.base[i]
        b = io.BytesIO()
        self.crop(img.convert("RGB")).save(b, "JPEG", qtables=self.qtables, subsampling=self.subsampling)
        data = b.getvalue()
        rgb = self.to_tensor(Image.open(io.BytesIO(data)).convert("RGB"))
        planes = bs.coefficient_planes(data)
        stats = np.zeros(12, np.float64)   # per component: nonzero excluded, count excluded, AC energy excluded, AC energy
        if self.excl is not None and self.subsampling == 0:
            for comp in range(3):
                x, ex = planes[comp], self.excl[64 * comp:64 * comp + 64]
                ex_ac = ex.copy(); ex_ac[0] = False
                e = (x.astype(np.float64) ** 2).sum((1, 2))
                stats[4 * comp] = np.count_nonzero(x[ex])
                stats[4 * comp + 1] = ex.sum() * x.shape[1] * x.shape[2]
                stats[4 * comp + 2] = e[ex_ac].sum()
                stats[4 * comp + 3] = e[1:].sum()
        y = torch.from_numpy(np.ascontiguousarray(planes[0]))
        c = torch.from_numpy(np.ascontiguousarray(np.concatenate(planes[1:], 0)))
        return rgb, y, c, target, len(data), scan_bytes(data), torch.from_numpy(stats)


def load_any(r, dev):
    with open(os.path.join(r, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(r, "result.json")) as f:
        res = json.load(f)
    if os.path.exists(os.path.join(r, "last.pt")):
        return load_run(r, dev)
    if cfg["mode"] == "pixel" and cfg["epochs"] == 0:   # published torchvision weights, never trained here
        return PixelClassifier(cfg["backbone"], NUM_CLASSES[cfg["dataset"]], pretrained=True).to(dev).eval(), cfg, res
    raise SystemExit(f"{r}: no checkpoint")


def read_back_tables(base, crop, qt, sub):
    b = io.BytesIO()
    crop(base[0][0].convert("RGB")).save(b, "JPEG", qtables=qt, subsampling=sub)
    _, q = bs.read_coefficients(b.getvalue())
    q = [[int(v) for v in row] for row in q]
    expect = [qt[0], qt[1], qt[1] if len(qt) == 2 else qt[2]]
    assert q == expect, "quantization tables in the file differ from the requested ones"
    return {"Y": q[0], "Cb": q[1], "Cr": q[2]}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["imagenet", "imagenette"], default="imagenet")
    p.add_argument("--data_root", required=True)
    p.add_argument("--runs", nargs="+", required=True, help="pixel and JPEG-convention DCT runs")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    p.add_argument("--qualities", type=int, nargs="+", default=[10, 30, 50, 70, 90])
    p.add_argument("--mask_k", type=int, default=24, help="low-frequency mask of the mask* conditions")
    p.add_argument("--discrepancy_images", type=int, default=2000)
    p.add_argument("--max_images", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = datasets.ImageFolder(f"{a.data_root}/val")
    if a.max_images:
        base = torch.utils.data.Subset(base, np.linspace(0, len(base) - 1, a.max_images).astype(int).tolist())
    crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
    lowfreq = fixed_mask("lowfreq", a.mask_k, 0, components=3).tolist()
    up = torch.tensor(bs.chroma_upsample_matrix(), dtype=torch.float32, device=dev)

    models = []
    for r in a.runs:
        if not os.path.exists(os.path.join(r, "result.json")):
            print(f"skipping {r}: not finished", flush=True)
            continue
        model, cfg, res = load_any(r, dev)
        model.eval()
        if cfg["mode"] != "pixel" and cfg.get("color") != "ycbcr_jpeg":
            print(f"skipping {r}: not a JPEG-convention DCT model", flush=True)
            continue
        kind = "pixel" if cfg["mode"] == "pixel" else "dct"
        learned = cfg["mode"] in ("topk", "learned", "hardconcrete", "xugate")
        if kind == "pixel" or not learned:
            conds = [c for c in a.conditions if c != "own444_sep"]
        else:
            conds = [c for c in a.conditions if c in ("std420", "std444", "own444_sep")]
        models.append({"name": res["run_id"], "mode": cfg["mode"], "kind": kind, "model": model, "conds": conds,
                       "mask": res.get("mask_binary") if kind == "dct" else None})
    std_ref = next((m["model"].dct_std for m in models if m["kind"] == "dct" and m["model"].dct_norm), None)
    print(f"{len(models)} models: " + ", ".join(m["name"] for m in models), flush=True)

    path = a.out or f"encoder_controls_{a.dataset}"
    out = {"method": __doc__, "env": env_info(), "n_images": len(base), "mask_k": a.mask_k,
           "lowfreq_mask": lowfreq, "results": [], "tables": {}, "excluded_band_stats": [], "discrepancy": []}
    bits = {}
    passes = []
    for cond in a.conditions:
        if cond == "own444_sep":
            for m in models:
                if cond in m["conds"]:
                    passes += [(cond, q, m["mask"], [m]) for q in a.qualities]
        else:
            ms = [m for m in models if cond in m["conds"]]
            if ms:
                passes += [(cond, q, lowfreq if CONDITIONS[cond][0] else None, ms) for q in a.qualities]

    for cond, q, mask, ms in passes:
        t0 = time.time()
        use_mask, chroma, sub = CONDITIONS[cond]
        qt, sub = encoder_tables(q, mask if use_mask else None, chroma, sub)
        label = f"{cond}|q{q}" + (f"|{ms[0]['name']}" if cond == "own444_sep" else "")
        out["tables"][label] = read_back_tables(base, crop, qt, sub)
        stats_mask = (mask if use_mask else lowfreq) if sub == 0 else None
        loader = DataLoader(Files(base, a.dataset, qt, sub, stats_mask), batch_size=a.batch_size,
                            num_workers=a.workers, multiprocessing_context="forkserver" if a.workers > 0 else None)
        acc = {m["name"]: {"pix": [], "bit": [], "agree": 0} for m in ms}
        disc_on = cond in ("std444", "mask444_sep") and q in (50, 90) and std_ref is not None
        dsum = None
        per_image_rel = []
        n_disc = 0
        n = nbytes = nscan = 0
        stat_sum = np.zeros(12)
        targets = []
        for rgb, y, c, target, nb, ns, st in loader:
            rgb, target = rgb.to(dev, non_blocking=True), target.to(dev, non_blocking=True)
            y, c = y.to(dev, non_blocking=True), c.to(dev, non_blocking=True)
            if sub == 0:
                coef = torch.cat([y, c], 1)
            else:
                coef = torch.cat([y, bs.upsample_chroma_dct(c[:, :64], up), bs.upsample_chroma_dct(c[:, 64:], up)], 1)
            for m in ms:
                logits, _ = m["model"](rgb)
                pred_pix = logits.argmax(1)
                acc[m["name"]]["pix"].append((pred_pix == target).cpu())
                if m["kind"] == "dct":
                    pred_bit = m["model"].classify_coefficients(coef)[0].argmax(1)
                    acc[m["name"]]["bit"].append((pred_bit == target).cpu())
                    acc[m["name"]]["agree"] += (pred_bit == pred_pix).sum().item()
            if disc_on and n_disc < a.discrepancy_images:
                dct_model = next(m["model"] for m in models if m["kind"] == "dct")
                take = min(a.discrepancy_images - n_disc, rgb.shape[0])
                ref = dct_model.dct_features(rgb[:take]).double()
                d = coef[:take].double() - ref
                sd = std_ref.double().view(1, -1, 1, 1)
                cur = {"abs_d": d.abs().sum((0, 2, 3)), "sq_d": (d * d).sum((0, 2, 3)), "abs_ref": ref.abs().sum((0, 2, 3)),
                       "abs_d_over_std": (d.abs() / sd).sum((0, 2, 3))}
                for f in FLOORS:
                    cur[f"abs_d_over_std_floor{f:g}"] = (d.abs() / sd.clamp_min(f)).sum((0, 2, 3))
                per_image_rel += (d.abs().mean((1, 2, 3)) / ref.abs().mean((1, 2, 3)).clamp_min(1e-9)).tolist()
                dsum = cur if dsum is None else {k: dsum[k] + v for k, v in cur.items()}
                n_disc += take
            n += target.numel(); nbytes += nb.sum().item(); nscan += ns.sum().item()
            stat_sum += st.sum(0).numpy()
            targets.append(target.cpu())
        size = 224 * 224
        bpp, bpp_scan = 8.0 * nbytes / n / size, 8.0 * nscan / n / size
        tgt_key = "targets"
        if tgt_key not in bits:
            bits[tgt_key] = torch.cat(targets).numpy().astype(np.int16)
        for m in ms:
            rec = {"model": m["name"], "mode": m["mode"], "kind": m["kind"], "condition": cond, "quality": q,
                   "subsampling": {2: "4:2:0", 0: "4:4:4"}[sub], "n_images": n, "bpp_total": bpp, "bpp_scan_only": bpp_scan}
            cp = torch.cat(acc[m["name"]]["pix"]).numpy()
            rec["acc_pixel_path"] = 100.0 * cp.mean()
            bits[f"{m['name']}__{cond}__q{q}__pix"] = np.packbits(cp)
            if m["kind"] == "dct":
                cb = torch.cat(acc[m["name"]]["bit"]).numpy()
                rec["acc_bitstream_path"] = 100.0 * cb.mean()
                rec["prediction_agreement_paths"] = 100.0 * acc[m["name"]]["agree"] / n
                bits[f"{m['name']}__{cond}__q{q}__bit"] = np.packbits(cb)
            out["results"].append(rec)
            print(f"{label} {m['name']}: {bpp:.3f} bpp | pixel path {rec['acc_pixel_path']:.2f}%"
                  + (f" | bitstream path {rec['acc_bitstream_path']:.2f}% | same class {rec['prediction_agreement_paths']:.2f}%"
                     if m["kind"] == "dct" else ""), flush=True)
        if stats_mask is not None:
            comp = {}
            for i, name in enumerate(["Y", "Cb", "Cr"]):
                nz, cnt, e_ex, e_ac = stat_sum[4 * i:4 * i + 4]
                comp[name] = {"excluded_bands": int(sum(1 for v in stats_mask[64 * i:64 * i + 64] if v < 0.5)),
                              "nonzero_fraction_excluded": nz / cnt if cnt else None,
                              "ac_energy_share_excluded": e_ex / e_ac if e_ac else None}
            out["excluded_band_stats"].append({"label": label, "condition": cond, "quality": q,
                                               "mask_of": "lowfreq" if cond != "own444_sep" else ms[0]["name"],
                                               "components": comp})
            print(f"{label} excluded bands: " + ", ".join(
                f"{k} nz {v['nonzero_fraction_excluded']:.2e} energy {v['ac_energy_share_excluded']:.2e}"
                for k, v in comp.items() if v["nonzero_fraction_excluded"] is not None), flush=True)
        if dsum is not None:
            npos = n_disc * 28 * 28
            rec = {"condition": cond, "quality": q, "n_images": n_disc,
                   "mean_abs_diff_per_band": (dsum["abs_d"] / npos).tolist(),
                   "rms_diff_per_band": (dsum["sq_d"] / npos).sqrt().tolist(),
                   "rel_diff_per_band": (dsum["abs_d"] / dsum["abs_ref"].clamp_min(1e-12)).tolist(),
                   "mean_abs_diff_over_std_per_band": (dsum["abs_d_over_std"] / npos).tolist(),
                   "train_std_per_band": std_ref.tolist(),
                   "per_image_rel_diff_percentiles": {str(pc): float(np.percentile(per_image_rel, pc))
                                                      for pc in (5, 25, 50, 75, 95)}}
            for f in FLOORS:
                rec[f"mean_abs_diff_over_std_floor{f:g}_per_band"] = (dsum[f"abs_d_over_std_floor{f:g}"] / npos).tolist()
            out["discrepancy"].append(rec)
        out["seconds_" + label] = time.time() - t0
        write_json(path + ".json", out)            # after every pass, so a later failure loses nothing
        np.savez_compressed(path + "_correct.npz", **bits)
    print(f"wrote {path}.json and {path}_correct.npz")


if __name__ == "__main__":
    main()
