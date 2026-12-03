#!/bin/bash
# DR vs DS, one job per (seed, variant): array index i -> seed i/2, variant DR (even) or DS (odd).
#   sbatch --array=0-9 -p mit_normal_gpu,mit_preemptable --requeue scripts/sbatch_v4.sh      # 5 seeds x 2 variants
# Budget: equal block forwards for every job. Default = what DR did in 10 minutes in the v3 runs
# (half its 20-minute count); override with FORWARD_BUDGET=..., or use BUDGET_MIN=10 for a time budget.
#SBATCH --job-name=evopress-v4
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --array=0-9
#SBATCH --output=runs/slurm/v4_%A_%a.out
#SBATCH --error=runs/slurm/v4_%A_%a.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniforge
eval "$(conda shell.bash hook)"
conda activate evopress
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf_cache}
export SEED=$((SLURM_ARRAY_TASK_ID / 2))
if [ $((SLURM_ARRAY_TASK_ID % 2)) -eq 0 ]; then export VARIANT=DR; else export VARIANT=DS; fi
if [ -z "$FORWARD_BUDGET" ] && [ -z "$BUDGET_MIN" ]; then
    export FORWARD_BUDGET=$(python - <<'PY'
import glob, json, statistics
v = [json.load(open(p))["summary"]["layer_forwards_executed"] for p in glob.glob("runs/v3_20min/DR_pop1_surr_restart_seed*.json")]
print(int(statistics.mean(v) / 2) if v else "")
PY
)
fi
echo "seed=$SEED variant=$VARIANT forward_budget=${FORWARD_BUDGET:-none} budget_min=${BUDGET_MIN:-none} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
bash scripts/run_v4.sh
