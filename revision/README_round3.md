# Third revision (electronics-4736394, December 2026)

This file adds the third-revision experiments to `README.md`, which describes the kit, the layout and jobs 0–13.
All outputs are written to `results/` (`$RESULTS_DIR` in `config.sh`). In the repository this folder, as used
for the third revision, is `results_round3.zip` (unpack it with `unzip -o results_round3.zip` in the repository root). Every run folder `results/runs/<id>/`
holds `config.json` (all arguments), `result.json` (accuracies, mask, software versions, code hash) and the
training log. `test_preds.npz` (per-image test predictions) is kept for the ImageNet runs. Checkpoints (`*.pt`)
and the datasets (`results/data/`) are not in the repository.

## Jobs of the third revision

Submit them from `~/TAP-CDP` on the cluster. Finished runs are skipped and interrupted runs resume.

| Job | Command | What it produces |
|---|---|---|
| 14 | `sbatch --export=ALL,SHARD=0 revision/job14_imagenet_round3.sh` and `SHARD=1` | ImageNet-1k ResNet-50, 16 epochs: pixel baseline (pretrained and new stem), seeds 42/123/456 of the 24-channel low-frequency mask, 24-channel budgeted TACS and all 192 channels, max-pool model with and without std floor 4 |
| 15 | `sbatch revision/job15_cifar_imagenette_round3.sh` | CIFAR-10: TACS temperature grid, hard-concrete TACS. Imagenette: std floor 1/4/16 (ResNet-50), ConvNeXt-T and Swin-T (pixel and DCT) |
| 16 | `sbatch --dependency=afterany:<14a>:<14b>:<15> revision/job16_measure_round3.sh` | predictions for paired tests, encoder controls, excluded bands, coefficient discrepancy, bitstream evaluation of the floor and modern models |
| 17 | `sbatch revision/job17_xugate_e2e_round3.sh` | CIFAR-10 Xu et al. gate retrained (static mask from the validation split) and its rate-accuracy points, end-to-end benchmark with the int16 kept-band pipelines |

Before job 15, download the ConvNeXt-T / Swin-T weights on the login node: `python revision/check_round3.py --download`.

## Numbers and figures of the paper

The numbers in the revised manuscript come from `paper_r3/summarize_round3.py`, and Figures 3–5 from
`paper_r3/make_figures_r3.py`. Both read only result files, need no GPU and run in seconds:

```bash
python revision/paper_r3/summarize_round3.py > results/report/summary_round3.txt
python revision/paper_r3/make_figures_r3.py      # -> results/report/paper_r3/*.pdf
```

Set `TAPCDP_RESULTS` to read a different result folder, or `TAPCDP_FIG_OUT` to write the figures elsewhere.

| Paper | Result files (in `results/`) | Produced by |
|---|---|---|
| Table 3 (GMACs) | `flops.json`, `report/flops*.csv` | `measure_flops.py` (job 4) |
| Table 5 (CIFAR design pilot) | `report/cifar_arch_pilot.csv`, `cifar_arch_reason.txt` | job 1p, `pick_cifar_arch.py` |
| Table 6, Figure 2 (CIFAR-10) | `runs/cifar10_resnet18_*` | jobs 1, 5, 15, 17; summary section "CIFAR-10" |
| Table 7, Figure 3 (sensitivity, masks) | `runs/cifar10_resnet18_learned_*tau5-*`, `runs/cifar10_resnet18_hc_*` | job 15; summary section "CIFAR-10"; `make_figures_r3.py` |
| Tables 8, 9 (Imagenette) | `runs/imagenette_*` | jobs 6, 11, 15; summary section "Imagenette runs" |
| Table 10 (ImageNet-1k) | `runs/imagenet_resnet50_*` | job 14; summary section "ImageNet-1k" |
| Table 11 (paired tests) | `runs/imagenet_resnet50_*/test_preds.npz` | jobs 14, 16 (step 1); summary section "paired tests" |
| Tables 12, 13, 14, 22, Figure 5, Table 17 | `encoder_controls_imagenet*.json/.npz` | job 16 (step 3), `encoder_controls.py` |
| Table 15 (std floor) | `bitstream_eval_imagenette_round3.json`, `bitstream_eval_imagenet_floor.json` | job 16 (step 5), `eval_bitstream.py` |
| Table 16, Figure 4 (Imagenette rate) | `rate_accuracy_imagenette.json` | job 11, `rate_accuracy.py` |
| CIFAR-10 rate (Xu gate, validation masks) | `rate_accuracy_cifar10_xuval.json`, `rate_accuracy_cifar10_lowq_xuval.json` | job 17 |
| Table 18 (decoding cost) | `TAP-CDP_update_R2/results/bitstream_bench_imagenet.json` (second-revision measurement, unchanged) | job 7, `bitstream_bench.py` |
| Table 19 (end to end) | `e2e_bench_v2_q90.json`, `e2e_bench_v2_q50.json` | job 17, `e2e_bench.py` |
| Table 20 (stage latency, energy) | `latency*.json`, `report/latency*.csv`, `report/energy*.csv` | job 4, `profile_latency.py` |
| Table 21 (original design) | `runs/cifar10_resnet18_*_e100` without design suffix | job 1 |

`e2e_bench_q90.json` / `e2e_bench_q50.json` (job 16) are the first end-to-end measurement, made before the
int16 kept-band transfer existed; the paper reports the `v2` files of job 17. `runs_round2_xugate/` keeps the
second-revision Xu-gate runs, whose static encoder mask was taken from the test set. Job 17 replaced them, and
the paper no longer uses them.

## Held-out validation splits

Model selection uses a held-out part of each training set, drawn by `common.heldout_split` with `split_seed=0`.
The split is independent of the run seed: 500 images per class for CIFAR-10, 50 for Imagenette, 10 for
ImageNet-1k. The lists are in `splits/` in the repository root. `dump_splits.py` writes them to `results/splits/` (CPU only):

```bash
python revision/dump_splits.py
```

## Software

Each `result.json` records the Python, PyTorch, torchvision, CUDA and cuDNN versions and a hash of the code.
`jpegcoef.c` (built by `build_jpegcoef.sh`) is the C reader. It returns the quantized coefficients
(`read_coefficients`) or dequantized, rearranged kept bands (`read_dequantized`).
