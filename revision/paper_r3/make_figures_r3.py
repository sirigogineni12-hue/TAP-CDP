"""Figures for the third revision, drawn from the logged result files (light CPU work).
  python3 make_figures_r3.py     -> ../manuscript_r3/img/{masks_cifar_r3,rate_imagenet_r3,rate_imagenette_r3}.pdf
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# Result folder: $TAPCDP_RESULTS, else the local copy next to the manuscript folder, else the repository
# layout (this script in TAP-CDP/revision/paper_r3/, results in TAP-CDP/results/).
R3 = os.environ.get("TAPCDP_RESULTS") or next(
    (p for p in (os.path.join(HERE, "..", "..", "cluster_results_round3"), os.path.join(HERE, "..", "..", "results"))
     if os.path.isdir(p)), os.path.join(HERE, "..", "..", "results"))
OUT = os.environ.get("TAPCDP_FIG_OUT") or (os.path.join(HERE, "..", "manuscript_r3", "img")
      if os.path.isdir(os.path.join(HERE, "..", "manuscript_r3")) else os.path.join(R3, "report", "paper_r3"))
os.makedirs(OUT, exist_ok=True)
SEEDS = (42, 123, 456)
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 8.5,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "pdf.fonttype": 42})
# Okabe-Ito colours
C = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2",
         red="#D55E00", purple="#CC79A7", grey="#999999")


def result(run):
    return json.load(open(os.path.join(R3, "runs", run, "result.json")))


# ------------------------------------------------------------------ masks
def masks():
    D = "ycbcr_stemnopool_s1_dctnorm_e100"
    rows = [(r"TACS" "\n" r"$\lambda=0.5$, 23–27 ch.", f"cifar10_resnet18_learned_lam0.5_init2_{D}"),
            (r"Hard-concrete" "\n" r"$\lambda=0.005$, 35–39 ch.", f"cifar10_resnet18_hc_lam0.005_init2_{D}"),
            (r"Budgeted TACS" "\n" r"$k=24$", f"cifar10_resnet18_topk_k24_{D}"),
            (r"Low-frequency" "\n" r"$k=24$", f"cifar10_resnet18_lowfreq_k24_{D}")]
    fig, axes = plt.subplots(len(rows), 3, figsize=(6.6, 2.05 * len(rows)), constrained_layout=True)
    cmap = matplotlib.colors.ListedColormap(["#FFFFFF", "#C6DBEF", "#6BAED6", "#08519C"])
    for i, (label, pre) in enumerate(rows):
        cnt = sum(np.asarray(result(f"{pre}_seed{s}")["mask_binary"]) > 0.5 for s in SEEDS).reshape(3, 8, 8)
        for c, comp in enumerate(["Y", "Cb", "Cr"]):
            ax = axes[i, c]
            ax.imshow(cnt[c], cmap=cmap, vmin=-0.5, vmax=3.5)
            for u in range(8):
                for v in range(8):
                    if cnt[c, u, v]:
                        ax.text(v, u, str(cnt[c, u, v]), ha="center", va="center", fontsize=8,
                                color="white" if cnt[c, u, v] == 3 else "black")
            ax.set_xticks(range(8))
            ax.set_yticks(range(8))
            ax.tick_params(length=0, labelsize=7.5)
            ax.set_xticks(np.arange(-0.5, 8), minor=True)
            ax.set_yticks(np.arange(-0.5, 8), minor=True)
            ax.grid(which="minor", color="#BBBBBB", linewidth=0.5)
            ax.tick_params(which="minor", length=0)
            if i == 0:
                ax.set_title(comp, fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel(label + "\n" + "vertical freq. $u$", fontsize=9.5)
            if i == len(rows) - 1:
                ax.set_xlabel("horizontal freq. $v$")
    fig.savefig(os.path.join(OUT, "masks_cifar_r3.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ ImageNet rate
def rate_imagenet():
    ec = json.load(open(os.path.join(R3, "encoder_controls_imagenet.json")))
    J = "_ycbcr_jpeg_stemnopool_dctnorm_e16"

    def curve(model_prefix, cond, path):
        pts = {}
        for r in ec["results"]:
            if r["condition"] == cond and r["model"].startswith(model_prefix):
                pts.setdefault(r["quality"], []).append((r["bpp_total"], r[path]))
        qs = sorted(pts)
        x = np.array([np.mean([p[0] for p in pts[q]]) for q in qs])
        y = np.array([np.mean([p[1] for p in pts[q]]) for q in qs])
        e = np.array([np.std([p[1] for p in pts[q]], ddof=1) if len(pts[q]) > 1 else 0 for q in qs])
        return x, y, e

    series = [
        ("Pixel, torchvision 90 ep., standard 4:2:0", "imagenet_resnet50_pixel_e0_", "std420", "acc_pixel_path", C["grey"], "o", "--"),
        ("Pixel, 16 ep. (ours), standard 4:2:0", "imagenet_resnet50_pixel_e16_", "std420", "acc_pixel_path", C["black"], "o", "-"),
        ("Pixel, 16 ep. (ours), standard 4:4:4", "imagenet_resnet50_pixel_e16_", "std444", "acc_pixel_path", C["black"], "s", ":"),
        ("Pixel, 16 ep. (ours), low-freq. masked 4:4:4", "imagenet_resnet50_pixel_e16_", "mask444_sep", "acc_pixel_path", C["purple"], "v", ":"),
        ("DCT low-freq. 24, masked 4:4:4 (bitstream)", "imagenet_resnet50_lowfreq_k24" + J, "mask444_sep", "acc_bitstream_path", C["blue"], "D", "-"),
        ("DCT low-freq. 24, masked 4:2:0 (bitstream)", "imagenet_resnet50_lowfreq_k24" + J, "mask420", "acc_bitstream_path", C["sky"], "^", "-"),
        ("DCT budgeted TACS 24, own mask 4:4:4 (bitstream)", "imagenet_resnet50_topk_k24" + J, "own444_sep", "acc_bitstream_path", C["orange"], "P", "-"),
        ("DCT all 192, standard 4:4:4 (bitstream)", "imagenet_resnet50_none" + J, "std444", "acc_bitstream_path", C["red"], "X", "-"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 4.3), constrained_layout=True)
    for label, pre, cond, path, col, mk, ls in series:
        x, y, e = curve(pre, cond, path)
        ax.errorbar(x, y, yerr=e if e.any() else None, color=col, marker=mk, ls=ls, ms=5, lw=1.4, capsize=2, label=label)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.75, 1, 1.5, 2, 3])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("bits per pixel (whole JPEG file incl. headers), log scale")
    ax.set_ylabel("top-1 accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=True)
    fig.savefig(os.path.join(OUT, "rate_imagenet_r3.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ Imagenette rate
def rate_imagenette():
    rr = json.load(open(os.path.join(R3, "rate_accuracy_imagenette.json")))["results"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.2), sharey=True, constrained_layout=True)
    series = [("Pixel, standard 4:2:0", "pixel_e20", C["black"], "o"),
              ("DCT all 192 (no pool), 4:4:4", "none_ycbcr_stemnopool_dctnorm_e20", C["red"], "X"),
              ("DCT low-freq. 24, masked 4:4:4", "lowfreq_k24_ycbcr_stemnopool_dctnorm_e20", C["blue"], "D"),
              ("DCT low-freq. 48, masked 4:4:4", "lowfreq_k48_ycbcr_stemnopool_dctnorm_e20", C["sky"], "^"),
              ("DCT budgeted TACS 24, masked 4:4:4", "topk_k24_ycbcr_stemnopool_dctnorm_e20", C["orange"], "P"),
              ("DCT random 24, masked 4:4:4", "random_k24_ycbcr_stemnopool_dctnorm_e20", C["grey"], "v")]
    for ax, bb in zip(axes, ["resnet18", "resnet50"]):
        for label, tag, col, mk in series:
            pts = sorted((r["bpp_total"], r["accuracy"]) for r in rr if r["model"] == f"imagenette_{bb}_{tag}_seed42")
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, ms=4.5, lw=1.3, label=label)
        ax.set_xscale("log")
        ax.set_xticks([0.2, 0.5, 1, 2, 3])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title("ResNet-18" if bb == "resnet18" else "ResNet-50")
        ax.set_xlabel("bits per pixel (whole file), log scale")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=8)
    fig.savefig(os.path.join(OUT, "rate_imagenette_r3.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    masks()
    rate_imagenet()
    rate_imagenette()
    print("written to", os.path.abspath(OUT))
