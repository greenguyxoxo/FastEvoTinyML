#!/bin/bash
# v3 as a batch job, one array task per seed.
#   BUDGET_MIN=20 sbatch --array=0-4 -p mit_normal_gpu,mit_preemptable --requeue scripts/sbatch_v3.sh
#SBATCH --job-name=evopress-v3
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --array=0
#SBATCH --output=runs/slurm/v3_%A_%a.out
#SBATCH --error=runs/slurm/v3_%A_%a.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniforge
eval "$(conda shell.bash hook)"
conda activate evopress
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf_cache}
export SEED=$SLURM_ARRAY_TASK_ID
nvidia-smi --query-gpu=name --format=csv,noheader
bash scripts/run_v3.sh
