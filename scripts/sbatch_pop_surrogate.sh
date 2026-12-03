#!/bin/bash
# Runs run_pop_surrogate.sh for seeds 0-4 (one GPU each, ~40 min per seed at BUDGET_MIN=10).
#   cd ~/EvoPress && mkdir -p runs/slurm && sbatch scripts/sbatch_pop_surrogate.sh
#   then: python scripts/compare_methods.py runs/pop_surrogate/*.json
#SBATCH --job-name=evopress-surr
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --output=runs/slurm/surr_%A_%a.out
#SBATCH --error=runs/slurm/surr_%A_%a.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniforge
eval "$(conda shell.bash hook)"
conda activate evopress
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf_cache}
export SEED=$SLURM_ARRAY_TASK_ID
nvidia-smi --query-gpu=name --format=csv,noheader
bash scripts/run_pop_surrogate.sh
