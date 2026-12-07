#!/bin/bash
#SBATCH --job-name=tapcdp_17_xugate_e2e_r3
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8          ## max allowed on cn4_mangala
#SBATCH --mem=80G                 ## <= 90G per GPU
#SBATCH --time=06:00:00
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

# Third revision, follow-up of jobs 15/16 (about 1.5 h).
# 1) Job 15 skipped the 15 CIFAR-10 Xu-gate runs: their second-revision folders (result.json, no checkpoint) were
#    present, so train_eval.py treated them as finished. They are moved to runs_round2_xugate/ (kept, not deleted)
#    and retrained; the new runs derive their static encoder mask from the validation split. Then the CIFAR-10
#    rate-accuracy points of the Xu gate are measured with these masks (job 16 step 2).
# 2) End-to-end benchmark again with the int16 kept-band pipelines (GPU dequantization), Q = 90 and 50.
#   sbatch revision/job17_xugate_e2e_round3.sh
cd "$SLURM_SUBMIT_DIR"
source revision/config.sh
activate_env
export PYTHONUNBUFFERED=1
echo "Job started at: $(date) on $(hostname), GPUs: ${CUDA_VISIBLE_DEVICES:-none}"
cd "$RESULTS_DIR"
mkdir -p runs_round2_xugate
for d in runs/cifar10_resnet18_xugate_*; do
  [ -d "$d" ] && [ ! -f "$d/last.pt" ] && mv "$d" runs_round2_xugate/ && echo "moved aside: $d"
done
CD="--dataset cifar10 --data_root $CIFAR_ROOT --backbone resnet18 --epochs 100 --workers 1 --color ycbcr --stem nopool_s1 --dct_norm"
LIST=logs/stage17_xugate_runs.txt; : > "$LIST"
for s in $SEEDS; do for lam in 0.0005 0.001 0.005 0.01 0.05; do
  echo "$CD --seed $s --mode xugate --lam $lam" >> "$LIST"
done; done
LIST=$LIST GPU=0 SHARD=0 NSHARDS=1 PARALLEL=4 bash "$KIT_DIR/run_list.sh"

finished() { for d in "$@"; do [ -f "$d/result.json" ] && echo "$d"; done; return 0; }
XU42=$(finished runs/cifar10_resnet18_xugate_*_seed42)
python "$KIT_DIR/rate_accuracy.py" --dataset cifar10 --data_root "$CIFAR_ROOT" --runs $XU42 \
  --qualities 10 30 50 70 90 --workers 7 --out rate_accuracy_cifar10_xuval.json || echo "rate-accuracy FAILED"
python "$KIT_DIR/rate_accuracy.py" --dataset cifar10 --data_root "$CIFAR_ROOT" --runs $XU42 \
  --qualities 1 2 3 5 7 --workers 7 --out rate_accuracy_cifar10_lowq_xuval.json || echo "rate-accuracy (low Q) FAILED"

EVAL_ROOT="$IMAGENET_ROOT"; [ -d "$EVAL_ROOT/val" ] || EVAL_ROOT="$IMAGENET_FT_ROOT"
D="ycbcr_jpeg_stemnopool_dctnorm_e16"
for q in 90 50; do
  python "$KIT_DIR/e2e_bench.py" --data_root "$EVAL_ROOT" --quality $q --workers 7 \
    --lowfreq_run runs/imagenet_resnet50_lowfreq_k24_${D}_seed42 --none_run runs/imagenet_resnet50_none_${D}_seed42 \
    --out e2e_bench_v2_q$q.json || echo "e2e Q=$q FAILED"
done
echo "Job ended at: $(date)"
