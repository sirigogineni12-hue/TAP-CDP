#!/bin/bash
#SBATCH --job-name=tapcdp_15_cifar_nette_r3
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8          ## max allowed on cn4_mangala
#SBATCH --mem=80G                 ## <= 90G per GPU
#SBATCH --time=14:00:00
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

# Third revision, small datasets (about 3-4 h in total).
# 1) CIFAR-10, ResNet-18, YCbCr / nopool_s1 / normalized (the CIFAR design of the paper), 100 epochs, 3 seeds,
#    4 runs at a time (about 7 min per run) -- Reviewer 1 Q4:
#    * TACS temperature sensitivity: tau_end 0.05 and 0.5 (paper: 0.1) at lambda 0.1, 0.5, 1   (18 runs)
#    * TACS with a hard-concrete (L0) gate, penalty lambda * sum of P(gate open), six lambdas  (18 runs)
#    * Xu et al. gate, the five lambdas of the paper, retrained (checkpoints lost); the static encoder mask is
#      now taken from the validation split (Reviewers 1-3)                                  (15 runs)
# 2) Imagenette, 20 epochs, batch 64, 3 seeds, 2 runs at a time:
#    * std floor 1, 4, 16 (and no floor, retrained) for ResNet-50 with all 192 channels, max-pool and
#      no-pool stems (Reviewer 2 comment 5; same recipe as job 11)                         (24 runs)
#    * ConvNeXt-T and Swin-T, pixel and DCT (all channels, 24-channel low-frequency, 24-channel budgeted TACS),
#      AdamW lr 1e-4, weight decay 0.05, same recipe for pixel and DCT (Reviewer 1 Q2)      (24 runs)
# Needs the ConvNeXt-T / Swin-T weights in $TORCH_HOME (check_round3.py --download on the login node).
#   sbatch revision/job15_cifar_imagenette_round3.sh
cd "$SLURM_SUBMIT_DIR"
source revision/config.sh
activate_env
export PYTHONUNBUFFERED=1
echo "Job started at: $(date) on $(hostname), GPUs: ${CUDA_VISIBLE_DEVICES:-none}"
cd "$RESULTS_DIR"
CD="--dataset cifar10 --data_root $CIFAR_ROOT --backbone resnet18 --epochs 100 --workers 1 --color ycbcr --stem nopool_s1 --dct_norm"
LIST=logs/stage15_cifar_runs.txt; : > "$LIST"
for s in $SEEDS; do
  for lam in 0.1 0.5 1; do for te in 0.05 0.5; do
    echo "$CD --seed $s --mode learned --tacs_init 2 --lam $lam --tau_end $te" >> "$LIST"
  done; done
  for lam in 0.0005 0.002 0.005 0.01 0.02 0.05; do
    echo "$CD --seed $s --mode hardconcrete --tacs_init 2 --lam $lam" >> "$LIST"
  done
  for lam in 0.0005 0.001 0.005 0.01 0.05; do
    echo "$CD --seed $s --mode xugate --lam $lam" >> "$LIST"
  done
done
LIST=$LIST GPU=0 SHARD=0 NSHARDS=1 PARALLEL=4 bash "$KIT_DIR/run_list.sh"

NE="--dataset imagenette --data_root $IMAGENETTE_ROOT --epochs 20 --batch_size 64 --workers 3"
JPEG="--color ycbcr_jpeg --dct_norm"
LIST=logs/stage15_imagenette_runs.txt; : > "$LIST"
for s in $SEEDS; do
  for stem in pool nopool; do
    echo "$NE --seed $s --backbone resnet50 --lr 0.01 --mode none $JPEG --stem $stem" >> "$LIST"
    for f in 1 4 16; do
      echo "$NE --seed $s --backbone resnet50 --lr 0.01 --mode none $JPEG --stem $stem --std_floor $f" >> "$LIST"
    done
  done
  for bb in convnext_tiny swin_t; do
    M="$NE --seed $s --backbone $bb --opt adamw --lr 1e-4 --weight_decay 0.05"
    echo "$M --mode pixel" >> "$LIST"
    echo "$M --mode none $JPEG" >> "$LIST"
    echo "$M --mode lowfreq --k 24 $JPEG" >> "$LIST"
    echo "$M --mode topk --k 24 $JPEG" >> "$LIST"
  done
done
LIST=$LIST GPU=0 SHARD=0 NSHARDS=1 PARALLEL=2 bash "$KIT_DIR/run_list.sh"
echo "Job ended at: $(date)"
