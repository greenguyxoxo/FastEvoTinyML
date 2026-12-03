#!/bin/bash
# v2 comparison as a batch job. Seed 0 only by default; for 5 seeds: sbatch --array=0-4 scripts/sbatch_pop_surrogate_v2.sh
#   BUDGET_MIN=10 sbatch scripts/sbatch_pop_surrogate_v2.sh
#SBATCH --job-name=evopress-v2
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --array=0
#SBATCH --output=runs/slurm/v2_%A_%a.out
#SBATCH --error=runs/slurm/v2_%A_%a.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniforge
eval "$(conda shell.bash hook)"
conda activate evopress
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf_cache}
export SEED=$SLURM_ARRAY_TASK_ID
nvidia-smi --query-gpu=name --format=csv,noheader
bash scripts/run_pop_surrogate_v2.sh
