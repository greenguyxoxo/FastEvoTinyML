#!/bin/bash
# Gradient surrogate on the existing quantization database, as ONE chain of Slurm jobs:
#   gate (does the gradient predictor rank real moves on Mistral?) -> DG, DGA x SEEDS runs -> summary
# The gate picks the best predictor (first / prior / regression) and cancels the runs if none has signal.
# The new runs use the same seeds and forward budget as the A/D/DR/DS runs, so the summary pairs them.
#
#   cd ~/EvoPress && bash scripts/submit_grad.sh            (optional: DOMAIN=sparse, SEEDS=5, VARIANTS="DG DGA")
#   second-order runs without waiting for the gate:  VARIANTS="DGP DGPA" NO_GATE_DEP=1 bash scripts/submit_grad.sh
set -eo pipefail
cd "$(dirname "$0")/.."
export MODEL=${MODEL:-mistralai/Mistral-7B-v0.3}
export DB_ROOT=${DB_ROOT:-$HOME/orcd/scratch/evopress_db}
export OUT=${OUT:-runs/levels}
export VARIANTS=${VARIANTS:-"DG DGA"}
DOMAIN=${DOMAIN:-quant}
SEEDS=${SEEDS:-5}
mkdir -p runs/slurm
# same forward budget as the earlier level runs (read back from one of them)
export FORWARD_BUDGET=${FORWARD_BUDGET:-$(python -c "
import glob, json
f = sorted(glob.glob('$OUT/$DOMAIN/A_pop1_seed*.json'))
print(json.load(open(f[0]))['summary']['forward_budget'] if f else '')")}
[ -n "$FORWARD_BUDGET" ] || { echo "no earlier $DOMAIN runs found in $OUT/$DOMAIN; set FORWARD_BUDGET"; exit 1; }
NV=$(wc -w <<< "$VARIANTS")
S="sbatch --parsable --kill-on-invalid-dep=yes --export=ALL"
GPU="--gres=gpu:1 --cpus-per-task=8"
jg=$($S -p mit_normal_gpu $GPU --mem=128G -t 01:00:00 -J lv-gradcheck-$DOMAIN -o runs/slurm/lv_gradcheck_${DOMAIN}_%j.out scripts/levels_job.sh gradcheck $DOMAIN)
# NO_GATE_DEP=1: variants that fix their own predictor (DGP, DGPA) start at once; the gate runs alongside for the record
DEP="--dependency=afterok:$jg"; [ "${NO_GATE_DEP:-0}" = 1 ] && DEP=""
ja=$($S -p mit_normal_gpu,mit_preemptable --requeue $GPU --mem=128G -t 01:30:00 -J lv-run-$DOMAIN $DEP \
     --array=0-$((NV * SEEDS - 1)) -o runs/slurm/lv_run_${DOMAIN}_%A_%a.out scripts/levels_job.sh run $DOMAIN)
js=$($S -p mit_normal --cpus-per-task=2 --mem=8G -t 00:20:00 -J lv-summary --dependency=afterany:$ja -o runs/slurm/lv_summary_%j.out scripts/levels_job.sh summary all)
echo "forward budget per run: $FORWARD_BUDGET"
echo "gate $jg -> runs $ja ($VARIANTS x $SEEDS seeds) -> summary $js"
echo "Gate result (after ~20-30 min):  cat $OUT/grad_check_$DOMAIN.json"
echo "Everything done:                 cat $OUT/summary.txt"
