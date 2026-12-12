#!/bin/bash
# Equal-wall-clock test: A and D get the wall-clock time DGP actually used.
# Their forward budget = (A's budget) x (mean DGP wall-clock / mean A wall-clock), read from the finished runs,
# so A and D run as long as DGP did, gradient refreshes included. Both domains, 5 seeds each, all in parallel.
# New runs: A_pop1_eqtime, D_pop1_surr_eqtime (the earlier A / D results are kept); summary.txt pairs them with DGP.
#
#   cd ~/EvoPress && bash scripts/submit_eqtime.sh            (optional: DOMAINS="quant", SEEDS=5)
set -eo pipefail
cd "$(dirname "$0")/.."
export MODEL=${MODEL:-mistralai/Mistral-7B-v0.3}
export DB_ROOT=${DB_ROOT:-$HOME/orcd/scratch/evopress_db}
export OUT=${OUT:-runs/levels}
export VARIANTS="AT DT"
SEEDS=${SEEDS:-5}
mkdir -p runs/slurm
S="sbatch --parsable --export=ALL"
GPU="--gres=gpu:1 --cpus-per-task=8"
deps=""
for DOMAIN in ${DOMAINS:-quant sparse}; do
    read -r BASE LONG FACTOR <<< "$(python -c "
import glob, json, statistics as st
def load(v): return [json.load(open(f))['summary'] for f in sorted(glob.glob('$OUT/$DOMAIN/' + v + '_seed*.json'))]
a, g = load('A_pop1'), load('DGP_pop1_gradsurr_prior')
assert a and g, 'need finished A_pop1 and DGP_pop1_gradsurr_prior runs in $OUT/$DOMAIN'
base = a[0]['forward_budget']
f = st.mean(s['search_wall_time_s'] for s in g) / st.mean(s['search_wall_time_s'] for s in a)
print(base, int(base * f), round(f, 2))")"
    echo "$DOMAIN: DGP used ${FACTOR}x A's wall-clock -> forward budget $BASE -> $LONG"
    ja=$(FORWARD_BUDGET=$LONG $S -p mit_normal_gpu,mit_preemptable --requeue $GPU --mem=128G -t 01:30:00 -J lv-eqtime-$DOMAIN \
         --array=0-$((2 * SEEDS - 1)) -o runs/slurm/lv_eqtime_${DOMAIN}_%A_%a.out scripts/levels_job.sh run $DOMAIN)
    echo "  runs $ja (A, D x $SEEDS seeds)"
    deps="$deps:$ja"
done
js=$($S -p mit_normal --cpus-per-task=2 --mem=8G -t 00:20:00 -J lv-summary --dependency=afterany$deps -o runs/slurm/lv_summary_%j.out scripts/levels_job.sh summary all)
echo "summary $js  ->  when done: cat $OUT/summary.txt"
echo "Key lines:  grep -A3 'eqtime vs DGP_pop1\|DGP_pop1_gradsurr_prior vs .*eqtime' $OUT/summary.txt"
