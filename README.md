# TAP-CDP, third revision (electronics-4736394)

Code, experiment scripts, logs and result files of the third revision of
*"Task-Aware DCT Coefficient Selection for JPEG Bitstream-Domain Image Classification: A Measured Study of
Accuracy, Bit-Rate, Decoding Cost and Latency"* (MDPI *Electronics*). Every number, table and figure in the
revised manuscript is produced by the code in `revision/` from the files in `results_round3.zip`.

| Path | Content |
|---|---|
| `revision/` | Complete experiment kit used for the third revision. Jobs 0–13 are described in `revision/README.md`, jobs 14–17 and the table/figure map in `revision/README_round3.md` |
| `revision/paper_r3/` | `summarize_round3.py` (all numbers of the manuscript) and `make_figures_r3.py` (Figures 3–5). Both read only result files and need no GPU |
| `results_round3.zip` | The `results/` folder of all runs: per-run `config.json`, `log.csv`, `result.json`, per-image ImageNet test predictions, SLURM logs, measurement files and reports. It contains no datasets and no model checkpoints. Machine-specific paths were replaced by `<repo>`, `<home>`, `<private-storage>` and `<shared-datasets>` |

The results are zipped because the repository's web upload is limited to 100 files at a time (the folder holds
about 1,850 files).

## Reproducing the numbers and figures from the logged results

```bash
cd TAP-CDP_update_R3
unzip results_round3.zip            # creates results/
python revision/paper_r3/summarize_round3.py > summary.txt   # compare with results/report/summary_round3.txt
python revision/paper_r3/make_figures_r3.py                  # writes results/report/paper_r3/*.pdf
```

## Re-running the experiments

Copy `revision/` to the repository root (it replaces the older `revision/` kit) and follow
`revision/README.md` and `revision/README_round3.md`. The jobs are SLURM scripts: set `--account`,
`--partition` and `--qos` for your cluster. Model selection uses held-out training images drawn by
`common.heldout_split` with `split_seed=0`, which does not depend on the run seed.
`python revision/dump_splits.py` writes these split lists to `results/splits/`.

## Main changes to the code since the second revision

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
