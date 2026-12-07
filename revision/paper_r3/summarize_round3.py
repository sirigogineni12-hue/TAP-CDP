"""Summarize the third-revision results for the manuscript (light CPU work: JSON + small npz files).
Run from anywhere:  python3 summarize_round3.py > summary_round3.txt
"""
import glob
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Result folder: $TAPCDP_RESULTS, else the local copy next to the manuscript folder, else the repository
# layout (this script in TAP-CDP/revision/paper_r3/, results in TAP-CDP/results/).
R3 = os.environ.get("TAPCDP_RESULTS") or next(
    (p for p in (os.path.join(HERE, "..", "..", "cluster_results_round3"), os.path.join(HERE, "..", "..", "results"))
     if os.path.isdir(p)), os.path.join(HERE, "..", "..", "results"))
RUNS = os.path.join(R3, "runs")
SEEDS = (42, 123, 456)


def res(run_id):
    p = os.path.join(RUNS, run_id, "result.json")
    return json.load(open(p)) if os.path.exists(p) else None


def seeds(prefix):
    out = []
    for s in SEEDS:
        r = res(f"{prefix}_seed{s}")
        if r is not None:
            out.append(r)
    return out


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def jacc(masks):
    sets = [set(np.flatnonzero(np.asarray(m) > 0.5)) for m in masks]
    js = [len(a & b) / max(1, len(a | b)) for a, b in itertools.combinations(sets, 2)]
    return float(np.mean(js)) if js else float("nan")


def section(t):
    print("\n" + "=" * 8 + " " + t + " " + "=" * 8)


# ---------------------------------------------------------------- CIFAR-10
section("CIFAR-10 ResNet-18, selected design (ycbcr nopool_s1 dctnorm)")
D = "ycbcr_stemnopool_s1_dctnorm_e100"
rows = [("CI-DCT", f"cifar10_resnet18_none_{D}")]
for lam in ["0.01", "0.05", "0.1", "0.5", "1"]:
    rows.append((f"TACS lam{lam} tau0.1", f"cifar10_resnet18_learned_lam{lam}_init2_{D}"))
    for t in ["0.05", "0.5"]:
        rows.append((f"TACS lam{lam} tau{t}", f"cifar10_resnet18_learned_lam{lam}_init2_tau5-{t}_{D}"))
for lam in ["0.0005", "0.002", "0.005", "0.01", "0.02", "0.05"]:
    rows.append((f"HC lam{lam}", f"cifar10_resnet18_hc_lam{lam}_init2_{D}"))
for lam in ["0.0005", "0.001", "0.005", "0.01", "0.05"]:
    rows.append((f"Xu lam{lam}", f"cifar10_resnet18_xugate_lam{lam}_{D}"))
for m in ["topk", "lowfreq", "random"]:
    for k in [8, 16, 24, 48, 96]:
        rows.append((f"{m} k{k}", f"cifar10_resnet18_{m}_k{k}_{D}"))
rows += [("pixel ImageNet stem", "cifar10_resnet18_pixel_e100"), ("pixel CIFAR stem", "cifar10_resnet18_pixel_stemcifar_e100")]
for label, pre in rows:
    rs = seeds(pre)
    if not rs:
        continue
    acc = [r["test_acc"] for r in rs]
    val = [r["val_acc"] for r in rs]
    extra = ""
    if "mask_binary" in rs[0]:
        bands = [int(sum(r["mask_binary"])) for r in rs]
        extra = f" static bands {bands} J={jacc([r['mask_binary'] for r in rs]):.2f}"
        if "active_bands_per_test_image" in rs[0]:
            extra += f" per-test-image {ms([r['active_bands_per_test_image'] for r in rs])} src={rs[0].get('mask_source')}"
        p = np.array(rs[0]["mask_probs"])
        b = np.array(rs[0]["mask_binary"])
        if label.startswith("TACS") or label.startswith("HC"):
            kept = p[b > 0.5]
            extra += (f" | seed42: kept within 0.01 of 0.5: {int(((kept > 0.49) & (kept < 0.51)).sum())}/{len(kept)},"
                      f" p<0.01: {int((p < 0.01).sum())}, p>0.99: {int((p > 0.99).sum())}")
    print(f"{label:22s} n={len(rs)} test {ms(acc)}  val {ms(val)}{extra}")

# ---------------------------------------------------------------- ImageNet
section("ImageNet-1k ResNet-50 (16 epochs)")
J = "ycbcr_jpeg_stemnopool_dctnorm_e16"
IM = {"lowfreq": f"imagenet_resnet50_lowfreq_k24_{J}", "topk": f"imagenet_resnet50_topk_k24_{J}",
      "none": f"imagenet_resnet50_none_{J}"}
for k, pre in IM.items():
    rs = seeds(pre)
    print(f"{k:8s} test per seed {[r['test_acc'] for r in rs]} -> {ms([r['test_acc'] for r in rs])};"
          f" val {ms([r['val_acc'] for r in rs])}; hours {[round(r['train_time_s']/3600, 2) for r in rs]}")
for rid in ["imagenet_resnet50_none_ycbcr_jpeg_dctnorm_e16_seed42", "imagenet_resnet50_none_ycbcr_jpeg_dctnorm_floor4_e16_seed42",
            "imagenet_resnet50_pixel_e0_seed42", "imagenet_resnet50_pixel_e16_seed42",
            "imagenet_resnet50_pixel_reinitstem_e16_seed42"]:
    r = res(rid)
    print(f"{rid}: test {r['test_acc']:.2f} val {r.get('val_acc')} hours {round(r.get('train_time_s', 0)/3600, 2)}")


def preds(run_id):
    z = np.load(os.path.join(RUNS, run_id, "test_preds.npz"))
    return z["pred"], z["target"]


def paired(a_id, b_id, n_boot=2000, rng=np.random.default_rng(0)):
    pa, t = preds(a_id)
    pb, t2 = preds(b_id)
    assert (t == t2).all()
    ca, cb = (pa == t), (pb == t)
    d = ca.astype(float) - cb.astype(float)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    boot = d[idx].mean(1) * 100
    n01 = int((~ca & cb).sum())
    n10 = int((ca & ~cb).sum())
    # exact McNemar via normal approximation with continuity correction (n large)
    from math import erf, sqrt
    z = (abs(n10 - n01) - 1) / sqrt(n10 + n01)
    pval = 2 * (1 - 0.5 * (1 + erf(z / sqrt(2))))
    agree = float((pa == pb).mean() * 100)
    return d.mean() * 100, np.percentile(boot, [2.5, 97.5]), n10, n01, pval, agree


section("ImageNet paired tests per seed (difference in top-1, bootstrap 95% CI, McNemar)")
for a, b in [("lowfreq", "none"), ("topk", "lowfreq"), ("topk", "none")]:
    for s in SEEDS:
        try:
            dm, ci, n10, n01, pv, ag = paired(f"{IM[a]}_seed{s}", f"{IM[b]}_seed{s}")
            print(f"{a}-{b} seed{s}: {dm:+.2f} CI [{ci[0]:+.2f}, {ci[1]:+.2f}] n10={n10} n01={n01} p={pv:.2g} pred-agree {ag:.1f}%")
        except Exception as ex:
            print(a, b, s, "ERR", ex)
for other in ["imagenet_resnet50_pixel_e16_seed42", "imagenet_resnet50_pixel_reinitstem_e16_seed42"]:
    dm, ci, n10, n01, pv, ag = paired(other, f"{IM['lowfreq']}_seed42")
    print(f"{other} - lowfreq42: {dm:+.2f} CI [{ci[0]:+.2f}, {ci[1]:+.2f}] p={pv:.2g}")

# ---------------------------------------------------------------- Imagenette
section("Imagenette runs (all configs found)")
groups = {}
for d in sorted(glob.glob(os.path.join(RUNS, "imagenette_*"))):
    rid = os.path.basename(d)
    pre = rid.rsplit("_seed", 1)[0]
    groups.setdefault(pre, []).append(rid)
for pre, ids in groups.items():
    rs = [res(i) for i in ids]
    rs = [r for r in rs if r]
    print(f"{pre:75s} n={len(rs)} test {ms([r['test_acc'] for r in rs])}")

section("Imagenette bitstream eval (round 3)")
be = json.load(open(os.path.join(R3, "bitstream_eval_imagenette_round3.json")))
agg = {}
for r in be["results"]:
    key = (r.get("model", r.get("run_id")).rsplit("_seed", 1)[0], r["quality"])
    agg.setdefault(key, []).append(r)
for (m, q), rs in sorted(agg.items()):
    pp = [r.get("acc_pixel_path") for r in rs]
    bp = [r.get("acc_bitstream_path") for r in rs]
    if None in bp:
        print(m, q, rs[0].keys())
        continue
    print(f"{m:72s} Q{q}: pixel {ms(pp)} bitstream {ms(bp)} gap {np.mean(bp)-np.mean(pp):+.2f} bpp {rs[0].get('bpp_total', 0):.3f}")

section("ImageNet bitstream eval std-floor (pool designs)")
bf = json.load(open(os.path.join(R3, "bitstream_eval_imagenet_floor.json")))
for r in bf["results"]:
    print(f"{r.get("model", r.get("run_id"))[-55:]:55s} Q{r['quality']}: pixel {r['acc_pixel_path']:.2f} bit {r['acc_bitstream_path']:.2f}"
          f" gap {r['acc_bitstream_path']-r['acc_pixel_path']:+.2f} bpp {r.get('bpp_total', 0):.3f}")

# ---------------------------------------------------------------- Encoder controls
section("Encoder controls on ImageNet val (50k); DCT models: mean over 3 seeds")
ec = json.load(open(os.path.join(R3, "encoder_controls_imagenet.json")))
tab = {}
for r in ec["results"]:
    m = r["model"]
    name = m.replace("imagenet_resnet50_", "").replace(f"_{J}", "").rsplit("_seed", 1)[0]
    tab.setdefault((r["condition"], r["quality"]), {}).setdefault(name, []).append(r)
for (cond, q), d in sorted(tab.items()):
    anyr = next(iter(d.values()))[0]
    line = f"{cond:15s} Q{q:<3d} bpp {anyr['bpp_total']:.3f} scan {anyr['bpp_scan_only']:.3f} |"
    for name, rs in d.items():
        if rs[0]["kind"] == "pixel":
            line += f" {name}={np.mean([r['acc_pixel_path'] for r in rs]):.2f}"
        else:
            line += (f" {name}: bit {np.mean([r['acc_bitstream_path'] for r in rs]):.2f}"
                     f"/pix {np.mean([r['acc_pixel_path'] for r in rs]):.2f}"
                     f"/agree {np.mean([r['prediction_agreement_paths'] for r in rs]):.1f}"
                     f"{'/bpp %.3f' % rs[0]['bpp_total'] if cond == 'own444_sep' else ''}")
    print(line)

section("Quantization tables (Q50, Q90): luma/chroma for std444 and mask444_sep")
for lab in ["std444|q50", "mask444_sep|q50", "mask444_sep|q90", "mask420|q50"]:
    t = ec["tables"].get(lab)
    if t:
        for comp, v in t.items():
            print(lab, comp, "kept(<255):", sum(x < 255 for x in v), np.array(v).reshape(8, 8).tolist())

section("Excluded-band statistics (lowfreq mask)")
for s in ec["excluded_band_stats"]:
    c = s["components"]
    print(f"{s['label']:18s} " + "  ".join(
        f"{k}: nz {v['nonzero_fraction_excluded']:.2e} E {100*v['ac_energy_share_excluded']:.1f}%" for k, v in c.items()))

section("Discrepancy stored vs recomputed coefficients (2000 images)")
for d in ec["discrepancy"]:
    std = np.array(d["train_std_per_band"])
    r0 = np.array(d["mean_abs_diff_over_std_per_band"])
    small = std < 1
    print(f"{d['condition']} Q{d['quality']}: per-image rel diff pct {json.dumps({k: round(100*v, 2) for k, v in d['per_image_rel_diff_percentiles'].items()})}")
    print(f"   |d|/std mean {r0.mean():.3f} max {r0.max():.2f}; bands std<1: {int(small.sum())} mean {r0[small].mean():.2f};"
          f" floor1 max {max(d['mean_abs_diff_over_std_floor1_per_band']):.2f} floor4 max {max(d['mean_abs_diff_over_std_floor4_per_band']):.3f}"
          f" floor16 max {max(d['mean_abs_diff_over_std_floor16_per_band']):.3f}")
    lf = np.array(ec["lowfreq_mask"]) > 0.5
    print(f"   lowfreq-kept bands |d|/std mean {r0[lf].mean():.3f} max {r0[lf].max():.3f}; excluded mean {r0[~lf].mean():.3f};"
          f" train std range kept {std[lf].min():.2f}-{std[lf].max():.1f}, excluded {std[~lf].min():.3f}-{std[~lf].max():.2f}")
    for comp, sl in [("Y", slice(0, 64)), ("Cb", slice(64, 128)), ("Cr", slice(128, 192))]:
        print(f"   {comp}: mean |d| {np.mean(d['mean_abs_diff_per_band'][sl]):.3f}, mean |d|/std {r0[sl].mean():.3f}")

# ---------------------------------------------------------------- end-to-end
for q in (90, 50):
    section(f"End-to-end v2 Q{q} (ImageNet val, 2048 images)")
    b = json.load(open(os.path.join(R3, f"e2e_bench_v2_q{q}.json")))
    print("bpp", b["bpp_total"], "idle W", round(b["idle_power_w"], 1), "protocol", {k: b["protocol"][k] for k in ("requests", "batch_iters", "rounds", "workers", "n_images")})
    for name, p in b["pipelines"].items():
        s = f"{name:26s}"
        if "batch1" in p:
            b1 = p["batch1"]
            s += " b1 " + " ".join(f"{k}={v['median_ms_per_image']:.3f}" for k, v in b1.items())
            s += f" (p10 {b1['total']['p10_ms']:.3f} p90 {b1['total']['p90_ms']:.3f})"
        if "batch64_sequential" in p:
            s += " | b64seq/img " + " ".join(f"{k}={v['median_ms_per_image']:.4f}" for k, v in p["batch64_sequential"].items())
        t = p["batch64_throughput"]
        s += (f" | thr {t['images_per_s']:.0f} img/s ({t['ms_per_image_amortized']:.4f} ms/img) cpu-sum {t['cpu_decode_ms_per_image_sum_over_workers']:.3f}"
              f" E {t['gpu_energy_mj_per_image_total']:.1f}/{t['gpu_energy_mj_per_image_above_idle']:.1f} mJ P {t['mean_gpu_board_power_w']:.0f}W acc {t['accuracy_on_these_images']:.2f}")
        print(s)

# ---------------------------------------------------------------- Xu rate (validation masks)
section("CIFAR rate-accuracy with Xu validation masks (seed 42)")
for f in ["rate_accuracy_cifar10_xuval.json", "rate_accuracy_cifar10_lowq_xuval.json"]:
    ra = json.load(open(os.path.join(R3, f)))
    rr = ra["results"]
    items = rr if isinstance(rr, list) else [dict(v, model=k) for k, v in rr.items()]
    for r in items[:40]:
        print(f, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, (list, dict))})
