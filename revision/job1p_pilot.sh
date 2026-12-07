#!/bin/bash
#SBATCH --job-name=tapcdp_1p_pilot
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8          ## max allowed on cn4_mangala
#SBATCH --mem=188G                ## max 94.4 GB per GPU on cn4_mangala
#SBATCH --time=04:00:00
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

# CIFAR-10 architecture pilot (about 1-1.5 h): 12 CI-DCT designs x 2 seeds + CIFAR pixel baseline.
# Submit from ~/TAP-CDP:  sbatch revision/job1p_pilot.sh

cd "$SLURM_SUBMIT_DIR"
echo "Job started at: $(date) on $(hostname), GPUs: ${CUDA_VISIBLE_DEVICES:-none}"
srun bash revision/stage1p_pilot.sh
echo "Job ended at: $(date)"
