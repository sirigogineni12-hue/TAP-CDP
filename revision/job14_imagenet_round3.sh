#!/bin/bash
#SBATCH --job-name=tapcdp_14_imagenet_r3
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8          ## max allowed on cn4_mangala
#SBATCH --mem=90G                 ## <= 90G per GPU
#SBATCH --time=24:00:00
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

# Third revision, ImageNet-1k, ResNet-50, same recipe as job 10 (16 epochs, SGD lr 0.05 cosine, batch 256,
# 256-pixel training copy). 13 runs of about 2 h, split over two jobs (SHARD=0: 7 runs, SHARD=1: 6 runs).
# The job-10 checkpoints were lost with the old ~/TAP-CDP folder, so the seed-42 models are retrained too.
#   * pixel ResNet-50 fine-tuned with exactly this protocol, pretrained stem and newly initialized stem
#     (Reviewer 1 Q6, Reviewer 2 comment 2, Reviewer 3)
#   * seeds 42, 123 and 456 of the 24-channel low-frequency mask, 24-channel budgeted TACS and all 192 channels
#     (Reviewer 1 Q7, Reviewer 2 comment 3, Reviewer 3)
#   * all 192 channels with the max-pool stem, without and with a std floor of 4 (Reviewer 2 comment 5; the
#     model with the largest pixel/bitstream gap in the second revision)
# Every run saves per-image test predictions (test_preds.npz). Finished runs are skipped and interrupted runs
# resume, so the same command can be resubmitted.
#   sbatch --export=ALL,SHARD=0 revision/job14_imagenet_round3.sh
#   sbatch --export=ALL,SHARD=1 revision/job14_imagenet_round3.sh
cd "$SLURM_SUBMIT_DIR"
source revision/config.sh
activate_env
export PYTHONUNBUFFERED=1
echo "Job started at: $(date) on $(hostname), GPUs: ${CUDA_VISIBLE_DEVICES:-none}, shard ${SHARD:-0}"
cd "$RESULTS_DIR"
ROOT="$IMAGENET_FT_ROOT"
DESIGN="--color ycbcr_jpeg --stem nopool --dct_norm"
C="--dataset imagenet --data_root $ROOT --backbone resnet50 --epochs 16 --lr 0.05 --batch_size 256 --workers 7"
LIST=logs/stage14_runs.txt; : > "$LIST"
echo "$C --seed 42 --mode pixel" >> "$LIST"
echo "$C --seed 42 --mode pixel --reinit_stem" >> "$LIST"
echo "$C --seed 42 --mode lowfreq --k 24 $DESIGN" >> "$LIST"
echo "$C --seed 42 --mode topk --k 24 $DESIGN" >> "$LIST"
echo "$C --seed 42 --mode none $DESIGN" >> "$LIST"
echo "$C --seed 42 --mode none --color ycbcr_jpeg --stem pool --dct_norm" >> "$LIST"
for s in 123 456; do
  echo "$C --seed $s --mode lowfreq --k 24 $DESIGN" >> "$LIST"
  echo "$C --seed $s --mode topk --k 24 $DESIGN" >> "$LIST"
  echo "$C --seed $s --mode none $DESIGN" >> "$LIST"
done
echo "$C --seed 42 --mode none --color ycbcr_jpeg --stem pool --dct_norm --std_floor 4" >> "$LIST"
LIST=$LIST GPU=0 SHARD=${SHARD:-0} NSHARDS=2 PARALLEL=1 bash "$KIT_DIR/run_list.sh"
echo "Job ended at: $(date)"
