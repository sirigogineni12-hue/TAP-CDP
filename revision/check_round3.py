"""Checks for the third-revision code. Run ONCE on the LOGIN node before submitting jobs 14-16 (CPU, 1-3 min):
  source revision/config.sh && activate_env && python revision/check_round3.py --download
--download fetches the ImageNet weights of ConvNeXt-T and Swin-T into $TORCH_HOME (compute nodes have no internet).
Every new model is built (random weights) and run forward and backward on a batch of 2 on the CPU.
"""
import argparse
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODERN, NUM_CLASSES, build_model  # noqa: E402
from rate_accuracy import chroma_mask_420, encoder_tables  # noqa: E402


def args(**kw):
    d = dict(mode="none", k=None, seed=0, epochs=10, no_pretrained=True, tacs_init=0.0, color="y", stem="pool",
             dct_norm=False, dataset="imagenette", backbone="resnet18", lam=0.0, tau_start=5.0, tau_end=0.1,
             reinit_stem=False)
    d.update(kw)
    return SimpleNamespace(**d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    print("TORCH_HOME =", os.environ.get("TORCH_HOME"))
    if a.download:
        import torchvision
        for name in MODERN + ("resnet50", "resnet18"):
            getattr(torchvision.models, name)(weights="IMAGENET1K_V1")
            print(f"weights of {name}: cached")

    jpeg = dict(color="ycbcr_jpeg", dct_norm=True)
    cases = [
        ("CIFAR TACS hard-concrete", args(dataset="cifar10", mode="hardconcrete", tacs_init=2.0, color="ycbcr",
                                          stem="nopool_s1", dct_norm=True, lam=0.01), 32),
        ("CIFAR TACS tau 5-0.5", args(dataset="cifar10", mode="learned", tacs_init=2.0, color="ycbcr",
                                      stem="nopool_s1", dct_norm=True, lam=0.5, tau_end=0.5), 32),
        ("ImageNet pixel ResNet-50, new stem", args(dataset="imagenet", backbone="resnet50", mode="pixel",
                                                    reinit_stem=True), 224),
        ("Imagenette ResNet-50 CI-DCT pool (std floor)", args(backbone="resnet50", mode="none", stem="pool", **jpeg), 224),
    ]
    for bb in MODERN:
        cases.append((f"Imagenette {bb} pixel", args(backbone=bb, mode="pixel"), 224))
        cases.append((f"Imagenette {bb} DCT all channels", args(backbone=bb, mode="none", **jpeg), 224))
        cases.append((f"Imagenette {bb} DCT lowfreq 24", args(backbone=bb, mode="lowfreq", k=24, **jpeg), 224))
        cases.append((f"Imagenette {bb} DCT budgeted TACS 24", args(backbone=bb, mode="topk", k=24, **jpeg), 224))
    ok = True
    for label, cfg, size in cases:
        try:
            m = build_model(cfg, NUM_CLASSES[cfg.dataset])
            if cfg.dct_norm:
                c = 64 * (3 if cfg.color != "y" else 1)
                m.set_dct_stats(torch.zeros(c), torch.full((c,), 0.1), 4.0)
                assert float(m.dct_std.min()) == 4.0, "std floor not applied"
            m.train()
            x = torch.randn(2, 3, size, size)
            logits, mask = m(x)
            assert logits.shape == (2, NUM_CLASSES[cfg.dataset]), logits.shape
            loss = logits.float().logsumexp(1).mean() + (mask.float().sum() if cfg.mode == "hardconcrete" else 0)
            loss.backward()
            m.eval()
            with torch.no_grad():
                logits, _ = m(x)
            extra = ""
            if cfg.mode != "pixel":
                probs, binary, _ = m.mask_state()
                extra = f", mask {int(binary.sum())}/{binary.numel()} channels"
                if cfg.color == "ycbcr_jpeg":
                    with torch.no_grad():
                        logits2, _ = m.classify_coefficients(m.dct_features(x))
                    assert torch.allclose(logits, logits2, atol=1e-4), "coefficient path differs from pixel path"
            print(f"ok   {label}: logits {tuple(logits.shape)}{extra}", flush=True)
        except Exception as e:
            ok = False
            print(f"FAIL {label}: {type(e).__name__}: {e}", flush=True)

    # encoder tables
    from common import fixed_mask
    mask = fixed_mask("lowfreq", 24, 0, components=3).tolist()
    t, sub = encoder_tables(50, mask, "separate", 0)
    assert len(t) == 3 and sub == 0 and sum(v < 255 for v in t[0]) == 16 and sum(v < 255 for v in t[1]) == 4
    t2, sub2 = encoder_tables(50, mask, "separate", 2)
    assert sum(v < 255 for v in t2[1]) == 16 and sub2 == 2
    assert sum(chroma_mask_420(mask[64:128])) == 16
    print("ok   encoder tables (16 luma / 4 chroma bands at 4:4:4, 16 subsampled chroma bands at 4:2:0)")
    try:
        import bitstream as bs
        bs.lib().read_dequantized
        print("ok   libjpegcoef.so has read_dequantized")
    except Exception as e:
        ok = False
        print(f"FAIL libjpegcoef.so: {e} -> run: bash revision/build_jpegcoef.sh")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED (send the output)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
