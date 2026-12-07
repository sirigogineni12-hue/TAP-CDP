"""End-to-end latency and throughput from JPEG bytes in memory to class predictions on the host
(third revision: Reviewer 1 question 5, Reviewer 2 comment 1, Reviewer 3).

Input: N ImageNet validation images (resize 256, centre crop 224), encoded at quality Q as
  std420 (standard tables, 4:2:0), std444 (standard tables, 4:4:4) and lowfreq444 (k-band low-frequency mask in
  separate Y/Cb/Cr tables, 4:4:4). ResNet-50 models (trained runs if given, else random weights; timing only).
Pipelines (all CPU work in C through libjpeg-turbo, on one CPU thread unless stated):
  rgb_std420         std420 file -> full decode to RGB -> pinned memory -> GPU -> normalize -> pixel ResNet-50
  rgb_std444         the same on the std444 file
  dct_via_rgb_lowfreq lowfreq444 file -> full decode to RGB -> GPU -> normalize, YCbCr, block DCT -> DCT ResNet-50
                     (the pipeline of the second revision, Table 12)
  bitstream_lowfreq  lowfreq444 file -> entropy decoding + dequantization + rearrangement in C (read_dequantized),
                     written directly into pinned memory -> GPU -> DCT ResNet-50 (normalization, mask, network)
  bitstream_py_lowfreq the same with the numpy dequantization/rearrangement of the second revision
  dct_via_rgb_none / bitstream_none: the 192-channel model on the std444 file
  bitstream_q16kept_lowfreq / bitstream_q16_none (added after the first run): entropy decoding only (C); the
                     QUANTIZED int16 coefficients of the bands the model keeps (24 of 192 for the low-frequency
                     mask, all 192 for the full model) are gathered on the CPU and sent to the GPU, which
                     dequantizes them and places them in the 192-channel layout. The quantization tables are read
                     from the first file (one encoder setting per file set). Host-side data per image: 24 x 28 x 28
                     x 2 B = 37.6 KB, against 150.5 KB for RGB and 602 KB for float32 coefficients.
Measurements:
  batch 1  : per-request latency = bytes in host memory -> predicted class back on the host, median / p90 over
             --requests requests, with the stage times (CPU decode, host-to-device copy, GPU part incl. result copy)
  batch 64 : (a) latency of one batch, sequential on one CPU thread (decode 64 files, copy, network), and the
                 per-image processing time = batch latency / 64;
             (b) throughput in images/s with --workers CPU worker processes decoding while the GPU runs
                 (DataLoader, pinned memory), over --rounds passes of the N files.
  energy   : GPU board energy (NVML) during (b), per image, total and above idle -- GPU only; CPU energy is not
             measured, the CPU decode time per image (sum over workers) is reported instead.
CUDA synchronization separates the stages; the GPU part ends when the predictions are on the host.
Output: e2e_bench.json
"""
import argparse
import ctypes
import io
import os
import statistics
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

import bitstream as bs
from common import MEAN, NUM_CLASSES, STD, DctClassifier, PixelClassifier, env_info, fixed_mask, load_run, write_json
from rate_accuracy import encoder_tables


def lat_stats(samples_ms, batch):
    s = sorted(samples_ms)
    pct = lambda q: s[min(len(s) - 1, int(q * len(s)))]
    med = statistics.median(s)
    return {"median_ms": med, "mean_ms": statistics.fmean(s), "p10_ms": pct(0.10), "p90_ms": pct(0.90),
            "median_ms_per_image": med / batch, "n": len(s), "batch": batch}


def decode_rgb_into(data, t):
    """libjpeg-turbo full decode straight into a (224, 224, 3) uint8 tensor (e.g. pinned memory)."""
    wh = np.zeros(2, np.int32)
    r = bs.lib().decode_pixels(data, len(data), ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_ubyte)),
                               t.numel(), 0, wh.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    if r != 0 or int(wh[0]) * int(wh[1]) * 3 != t.numel():
        raise ValueError("decode failed or unexpected image size")


_INFO = np.zeros(16, np.int32)


def read_coef_into(data, t):
    """C reader (entropy decoding, dequantization, rearrangement) straight into a (192, 28, 28) float32 tensor."""
    if bs.read_dequantized_into(data, t.data_ptr(), t.numel(), _INFO) != 3:
        raise ValueError("expected a 3-component 4:4:4 JPEG of the right size")


def read_coef_py_into(data, t):
    t.numpy()[...] = bs.coefficient_tensor(data)


class Q16Kept:
    """Quantized int16 coefficients of the kept channels (channel = 64 * component + band), shape (K, 28, 28)."""

    def __init__(self, keep):
        self.comp = np.array([c // 64 for c in keep]); self.band = np.array([c % 64 for c in keep])

    def __call__(self, data, t):
        comps, _ = bs.read_coefficients(data)
        t.numpy()[...] = np.stack(comps)[self.comp, :, :, self.band]


DECODERS = {"rgb": decode_rgb_into, "coef": read_coef_into, "coef_py": read_coef_py_into}
SHAPES = {"rgb": ((224, 224, 3), torch.uint8), "coef": ((192, 28, 28), torch.float32),
          "coef_py": ((192, 28, 28), torch.float32)}
KEEP = {}


def add_q16(name, keep):
    DECODERS[name] = Q16Kept(keep)
    SHAPES[name] = ((len(keep), 28, 28), torch.int16)
    KEEP[name] = keep


class Blobs(Dataset):
    """Decodes in DataLoader workers; also returns the thread CPU time spent decoding."""

    def __init__(self, blobs, labels, kind, decoder, shape_dtype):
        self.blobs, self.labels, self.kind = blobs, labels, kind
        self.decoder, self.shape_dtype = decoder, shape_dtype   # carried along: workers re-import this module

    def __len__(self):
        return len(self.blobs)

    def __getitem__(self, i):
        shape, dtype = self.shape_dtype
        t = torch.empty(shape, dtype=dtype)
        c0 = time.thread_time()
        self.decoder(self.blobs[i], t)
        return t, self.labels[i], time.thread_time() - c0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True, help="ImageNet root with val/")
    p.add_argument("--lowfreq_run", default=None, help="trained JPEG-convention DCT run with the lowfreq mask")
    p.add_argument("--none_run", default=None, help="trained JPEG-convention DCT run with all 192 channels")
    p.add_argument("--n_images", type=int, default=2048)
    p.add_argument("--quality", type=int, default=90)
    p.add_argument("--k", type=int, default=24)
    p.add_argument("--requests", type=int, default=1000)
    p.add_argument("--batch_iters", type=int, default=30)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--only", nargs="*", default=None, help="run only these pipelines")
    p.add_argument("--out", default="e2e_bench.json")
    a = p.parse_args()

    assert torch.cuda.is_available(), "needs a CUDA GPU"
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(1)
    amp = a.dtype == "bf16"

    base = datasets.ImageFolder(f"{a.data_root}/val")
    idx = np.linspace(0, len(base) - 1, a.n_images).astype(int).tolist()
    crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
    imgs, labels = [], []
    for i in idx:
        img, y = base[i]
        imgs.append(crop(img.convert("RGB"))); labels.append(y)
    mask = fixed_mask("lowfreq", a.k, 0, components=3).tolist()
    add_q16("q16_lowfreq", [c for c in range(192) if mask[c] > 0.5])
    add_q16("q16_all", list(range(192)))

    def encode(tabs_sub):
        out = []
        for im in imgs:
            b = io.BytesIO()
            im.save(b, "JPEG", qtables=tabs_sub[0], subsampling=tabs_sub[1])
            out.append(b.getvalue())
        return out

    files = {"std420": encode(encoder_tables(a.quality, None, "shared", 2)),
             "std444": encode(encoder_tables(a.quality, None, "shared", 0)),
             "lowfreq444": encode(encoder_tables(a.quality, mask, "separate", 0))}

    # Models (weights do not change the timing; trained runs also give a sanity-check accuracy).
    pixel = PixelClassifier("resnet50", 1000, pretrained=True).to(dev).eval()
    dct = {}
    for name, run, mode in [("lowfreq", a.lowfreq_run, "lowfreq"), ("none", a.none_run, "none")]:
        if run:
            dct[name] = load_run(run, dev)[0]
        else:
            dct[name] = DctClassifier("resnet50", 1000, mode, k=a.k, pretrained=False, color="ycbcr_jpeg",
                                      stem="nopool", dct_norm=True).to(dev).eval()
    mean = torch.tensor(MEAN["imagenet"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD["imagenet"], device=dev).view(1, 3, 1, 1)

    def norm(u8):
        return (u8.permute(0, 3, 1, 2).float().div_(255.0) - mean) / std

    def gpu_dequant(fkey, kind):
        """int16 kept coefficients (B, K, 28, 28) -> dequantized float32 (B, 192, 28, 28) on the GPU."""
        keep = KEEP[kind]
        _, q = bs.read_coefficients(files[fkey][0])
        qk = torch.tensor([q[c // 64, c % 64] for c in keep], dtype=torch.float32, device=dev).view(1, -1, 1, 1)
        idx = torch.tensor(keep, device=dev)

        def f(x):
            z = torch.zeros(x.shape[0], 192, 28, 28, device=dev)
            z[:, idx] = x.float() * qk
            return z
        return f
    dq_low, dq_all = gpu_dequant("lowfreq444", "q16_lowfreq"), gpu_dequant("std444", "q16_all")

    pipelines = {
        "rgb_std420": ("std420", "rgb", lambda x: pixel(norm(x))[0]),
        "rgb_std444": ("std444", "rgb", lambda x: pixel(norm(x))[0]),
        "dct_via_rgb_lowfreq": ("lowfreq444", "rgb", lambda x: dct["lowfreq"](norm(x))[0]),
        "bitstream_lowfreq": ("lowfreq444", "coef", lambda x: dct["lowfreq"].classify_coefficients(x)[0]),
        "bitstream_py_lowfreq": ("lowfreq444", "coef_py", lambda x: dct["lowfreq"].classify_coefficients(x)[0]),
        "dct_via_rgb_none": ("std444", "rgb", lambda x: dct["none"](norm(x))[0]),
        "bitstream_none": ("std444", "coef", lambda x: dct["none"].classify_coefficients(x)[0]),
        "bitstream_q16kept_lowfreq": ("lowfreq444", "q16_lowfreq", lambda x: dct["lowfreq"].classify_coefficients(dq_low(x))[0]),
        "bitstream_q16_none": ("std444", "q16_all", lambda x: dct["none"].classify_coefficients(dq_all(x))[0]),
    }
    if a.only:
        pipelines = {k: v for k, v in pipelines.items() if k in a.only}
    res = {"method": __doc__, "protocol": vars(a), "env": env_info(),
           "bpp_total": {k: 8.0 * float(np.mean([len(d) for d in v])) / (224 * 224) for k, v in files.items()},
           "pipelines": {}}
    try:
        import pynvml
        pynvml.nvmlInit()
        nvml = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        from profile_latency import PowerSampler
        s = PowerSampler(nvml); s.start(); time.sleep(3); s.running = False; s.join()
        res["idle_power_w"] = statistics.fmean(s.samples)
    except Exception as e:
        nvml = None
        res["energy_error"] = str(e)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for name, (fkey, kind, run) in pipelines.items():
            blobs = files[fkey]
            shape, dtype = SHAPES[kind]
            dec = DECODERS[kind]
            rec = {"file": fkey, "input": kind}
            # ---- batch 1: per-request latency with stage times ----
            host = torch.empty((1,) + shape, dtype=dtype).pin_memory()
            tot, t_dec, t_h2d, t_gpu = [], [], [], []
            for i in range(a.requests + 50):
                data = blobs[i % len(blobs)]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                dec(data, host[0])
                t1 = time.perf_counter()
                x = host.to(dev, non_blocking=True)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                pred = run(x).argmax(1).cpu()
                t3 = time.perf_counter()
                if i >= 50:
                    tot.append((t3 - t0) * 1e3); t_dec.append((t1 - t0) * 1e3)
                    t_h2d.append((t2 - t1) * 1e3); t_gpu.append((t3 - t2) * 1e3)
            rec["batch1"] = {"total": lat_stats(tot, 1), "cpu_decode": lat_stats(t_dec, 1),
                             "h2d": lat_stats(t_h2d, 1), "gpu_incl_result_copy": lat_stats(t_gpu, 1)}
            # ---- batch 64, sequential on one CPU thread ----
            host = torch.empty((64,) + shape, dtype=dtype).pin_memory()
            tot, t_dec, t_h2d, t_gpu = [], [], [], []
            for it in range(a.batch_iters + 3):
                start = (it * 64) % (len(blobs) - 64)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for j in range(64):
                    dec(blobs[start + j], host[j])
                t1 = time.perf_counter()
                x = host.to(dev, non_blocking=True)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                pred = run(x).argmax(1).cpu()
                t3 = time.perf_counter()
                if it >= 3:
                    tot.append((t3 - t0) * 1e3); t_dec.append((t1 - t0) * 1e3)
                    t_h2d.append((t2 - t1) * 1e3); t_gpu.append((t3 - t2) * 1e3)
            rec["batch64_sequential"] = {"total": lat_stats(tot, 64), "cpu_decode": lat_stats(t_dec, 64),
                                         "h2d": lat_stats(t_h2d, 64), "gpu_incl_result_copy": lat_stats(t_gpu, 64)}
            # ---- batch 64, throughput with worker processes decoding in parallel ----
            loader = DataLoader(Blobs(blobs, labels, kind, DECODERS[kind], SHAPES[kind]), batch_size=64, num_workers=a.workers, pin_memory=True,
                                prefetch_factor=4, persistent_workers=True)
            for x, _, _ in loader:          # warm-up pass (worker start-up excluded from the timing)
                run(x.to(dev, non_blocking=True)).argmax(1).cpu()
            sampler = None
            if nvml is not None:
                from profile_latency import PowerSampler
                sampler = PowerSampler(nvml); sampler.start()
            correct = n = 0
            cpu_s = 0.0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(a.rounds):
                for x, y, c in loader:
                    pred = run(x.to(dev, non_blocking=True)).argmax(1).cpu()
                    correct += (pred == y).sum().item(); n += y.numel(); cpu_s += c.sum().item()
            el = time.perf_counter() - t0
            del loader
            thr = {"images": n, "seconds": el, "images_per_s": n / el, "ms_per_image_amortized": el / n * 1e3,
                   "cpu_decode_ms_per_image_sum_over_workers": cpu_s / n * 1e3, "accuracy_on_these_images": 100.0 * correct / n}
            if sampler is not None:
                sampler.running = False; sampler.join()
                pw = statistics.fmean(sampler.samples)
                thr.update(mean_gpu_board_power_w=pw, gpu_energy_mj_per_image_total=pw * el / n * 1e3,
                           gpu_energy_mj_per_image_above_idle=(pw - res["idle_power_w"]) * el / n * 1e3)
            rec["batch64_throughput"] = thr
            res["pipelines"][name] = rec
            print(f"{name:22s} b1 {rec['batch1']['total']['median_ms']:.3f} ms "
                  f"(decode {rec['batch1']['cpu_decode']['median_ms']:.3f}, h2d {rec['batch1']['h2d']['median_ms']:.3f}, "
                  f"gpu {rec['batch1']['gpu_incl_result_copy']['median_ms']:.3f}) | b64 seq "
                  f"{rec['batch64_sequential']['total']['median_ms']:.1f} ms ({rec['batch64_sequential']['total']['median_ms_per_image']:.3f} ms/img)"
                  f" | {thr['images_per_s']:.0f} img/s with {a.workers} workers | acc {thr['accuracy_on_these_images']:.1f}%",
                  flush=True)
            write_json(a.out, res)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
