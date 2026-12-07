# TAP-CDP: Task-Aware DCT Coefficient Selection for JPEG Bitstream-Domain Classification

Code, experiment scripts, logs and result files for the manuscript
*"Task-Aware DCT Coefficient Selection for JPEG Bitstream-Domain Image Classification: A Measured Study of
Accuracy, Bit-Rate, Decoding Cost and Latency"* (MDPI *Electronics*, manuscript electronics-4736394, third
revision; earlier versions: electronics-4595630).

> **Note on the first submission.** Several values in the first submission (the per-stage latency
> decomposition, energy values, the FLOPs of the pruned models, the bit-rate table, and the curves and
> mask figures) were not produced by measured runs of this code; an earlier version of this README listed
> the hardware metrics as *simulated*. These results have been withdrawn. Every number in the current
> manuscript is produced by the scripts in `revision/` and is stored in `results_round3.zip` (one table,
> the decoding cost, in `TAP-CDP_update_R2/results/`).

## Repository layout

| Path | Content |
|---|---|
| `tap_hybridnet.py` | Original TACS module and `ModifiedResNet` (kept unchanged; the revision imports them) |
| `train.py`, `main.py`, `dataset.py`, `models.py`, `losses.py`, `compression.py`, `eval.py`, `config.yaml`, `scripts/` | Original training code of the first submission |
| `revision/` | Current experiment kit (third revision): training and evaluation, TACS and its hard-concrete variant, baselines, FLOPs, latency and energy, real JPEG bit-rate, the JPEG bitstream reader (`jpegcoef.c`), encoder controls, end-to-end benchmark, SLURM job files. Jobs 0–13: `revision/README.md`; jobs 14–17 and the map from every table and figure to its files: `revision/README_round3.md` |
| `revision/paper_r3/` | `summarize_round3.py` (all numbers of the current manuscript) and `make_figures_r3.py` (Figures 3–5) |
| `results_round3.zip` | The complete `results/` folder used for the current manuscript (about 1,850 files, zipped): per-run `config.json`, `log.csv`, `result.json`, per-image ImageNet test predictions, SLURM logs, measurement files and reports. It contains no datasets and no model checkpoints |
| `splits/` | Held-out validation split lists (training images used for model selection): CIFAR-10, Imagenette, ImageNet-1k |
| `results/` | Results of the first revision (superseded by `results_round3.zip`, kept for reference) |
| `TAP-CDP_update_R2/` | Code and results as of the second revision (kept for reference) |
| `legacy_first_submission/` | Figures of the first submission (withdrawn) |

Two problems of the original code are documented and handled in `revision/`:
- `tap_hybridnet.block_dct` fails unless the image height is 512 pixels. `revision/common.py` contains a
  corrected version; `revision/test_block_dct.py` shows that both agree wherever the original runs.
- TACS starts with every coefficient switched off (`w = 0`), which makes training diverge. The revision
  runs use an all-on start (`--tacs_init 2`); the diverging runs are kept in the results and reported.

## Reproducing the numbers and figures from the logged results

```bash
unzip -o results_round3.zip                                   # creates/updates results/
python revision/paper_r3/summarize_round3.py > summary.txt    # compare with results/report/summary_round3.txt
python revision/paper_r3/make_figures_r3.py                   # writes results/report/paper_r3/*.pdf
```

Both scripts read only result files and need no GPU. Every run folder `results/runs/<run id>/` holds
`config.json` (all arguments), `log.csv` (per-epoch loss, temperature, kept channels, validation accuracy,
epoch time) and `result.json` (validation and test accuracy, the learned mask, software and GPU environment and
a SHA-256 fingerprint of the code). Machine-specific paths were replaced by `<repo>`, `<home>`,
`<private-storage>` and `<shared-datasets>`.

## Re-running the experiments

```bash
bash revision/setup_env.sh          # conda environment, CIFAR-10, pretrained weights
bash revision/get_imagenette.sh     # Imagenette (about 0.33 GB)
bash revision/build_jpegcoef.sh     # JPEG coefficient reader (needs libjpeg-turbo headers)
```

ImageNet-1k is not downloaded by the scripts (it needs an ImageNet account): set `IMAGENET_ROOT` in
`revision/config.sh` to a folder with `train/` and `val/` (one subfolder per class);
`revision/job9_prep_imagenet256.sh` makes the 256-pixel training copy. The jobs (`revision/job*.sh`) are SLURM
scripts; set `--account`, `--partition` and `--qos` for your cluster. Model selection uses held-out training
images drawn by `common.heldout_split` with `split_seed=0`, independent of the run seed
(`python revision/dump_splits.py` writes the lists in `splits/`). Experiments ran on NVIDIA RTX PRO 6000
Blackwell Max-Q GPUs; seeds 42, 123 and 456.

## Main changes to the code in the third revision

- Hard-concrete (L0) variant of TACS (`--mode hardconcrete`), and a pixel baseline with a newly initialized stem (`--reinit_stem`).
- Standardization floor for the DCT input (`--std_floor`), and ConvNeXt-T and Swin-T backbones.
- Xu et al. gate: the static encoder mask is now taken from the validation split, not the test set (`xu_val_mask.py`).
- `read_dequantized` in `jpegcoef.c`: dequantization and channel rearrangement of the kept bands in C.
- `e2e_bench.py`: end to end from JPEG bytes to predictions, including int16 kept-band transfer with GPU dequantization.
- `encoder_controls.py`: standard 4:2:0 / 4:4:4, masked 4:4:4 with shared or separate chroma tables, masked 4:2:0,
  excluded-band statistics and the stored-versus-recomputed coefficient discrepancy.
- `predict.py`: per-image test predictions for the paired tests (bootstrap CI, McNemar).

## Datasets

CIFAR-10 (https://www.cs.toronto.edu/~kriz/cifar.html), Imagenette (https://github.com/fastai/imagenette),
ImageNet-1k (https://www.image-net.org) and COCO val2017 (https://cocodataset.org) are not included.
