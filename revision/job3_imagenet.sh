#!/bin/bash
#SBATCH --job-name=tapcdp_3_imagenet
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8          ## max allowed on cn4_mangala
#SBATCH --mem=188G                ## max 94.4 GB per GPU on cn4_mangala
#SBATCH --time=24:00:00
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

# ImageNet runs on both GPUs. Submit after job 2. If it hits the 24 h limit, submit it again: it continues where it stopped.
# Submit from ~/TAP-CDP:  sbatch revision/job3_imagenet.sh

cd "$SLURM_SUBMIT_DIR"
echo "Job started at: $(date) on $(hostname), GPUs: ${CUDA_VISIBLE_DEVICES:-none}"
srun bash revision/stage3_imagenet.sh
echo "Job ended at: $(date)"
