#!/bin/bash
#SBATCH --job-name=tapcdp_0_checks
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8          ## max allowed on cn4_mangala
#SBATCH --mem=94G                ## max 94.4 GB per GPU on cn4_mangala
#SBATCH --time=00:30:00
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

# GPU test, corrected-DCT test, FLOPs. A few minutes.
# Submit from ~/TAP-CDP:  sbatch revision/job0_checks.sh

cd "$SLURM_SUBMIT_DIR"
echo "Job started at: $(date) on $(hostname), GPUs: ${CUDA_VISIBLE_DEVICES:-none}"
srun bash revision/stage0_checks.sh
echo "Job ended at: $(date)"
