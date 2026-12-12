#!/bin/bash
# FastEvo (Akash's speedups) vs FastEvo + our surrogate (FD) vs FastEvo + surrogate + restarts + archive (FDR),
# paper setting, Mistral-7B at 37.5%, 5 seeds, 45-min budget, L40S (same budget and GPU as runs/paper_45min).
#
#   cd ~/EvoPress && bash scripts/setup_fastevo_dr.sh && bash scripts/submit_fastevo_dr.sh
#   options: VARIANTS="F FD FDR FR", SEEDS=5, BUDGET_MIN=45
set -eo pipefail
cd "$(dirname "$0")/.."
export VARIANTS=${VARIANTS:-"F FD FDR"} BUDGET_MIN=${BUDGET_MIN:-45} DR_DIR=${DR_DIR:-$HOME/fastevo-dr}
SEEDS=${SEEDS:-5}
[ -f "$DR_DIR/src/dr_surrogate.py" ] || { echo "run scripts/setup_fastevo_dr.sh first"; exit 1; }
mkdir -p runs/slurm
GRES="gpu:1"
for P in mit_normal_gpu mit_preemptable; do
    T=$(sinfo -h -p $P -o %G 2>/dev/null | tr ',' '\n' | grep -io 'gpu:l40s' | head -1)
    [ -n "$T" ] && { GRES="$T:1"; break; }
done
to_min () { local t=$1 d=0; [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }; IFS=: read -r a b c <<< "$t";
            [ -z "$c" ] && { c=$b; b=$a; a=0; }; echo $(( d*1440 + 10#$a*60 + 10#$b )); }
LIM=$((BUDGET_MIN + 75))
for P in mit_normal_gpu mit_preemptable; do
    L=$(sinfo -h -p $P -o %l 2>/dev/null | head -1)
    [ -n "$L" ] && [ "$L" != infinite ] && [ "$(to_min $L)" -lt $LIM ] && LIM=$(to_min $L)
done
NV=$(wc -w <<< "$VARIANTS")
ja=$(sbatch --parsable --export=ALL -p mit_normal_gpu,mit_preemptable --requeue --gres=$GRES --cpus-per-task=8 --mem=128G \
     -t $LIM -J fastevo-dr --array=0-$((NV * SEEDS - 1)) -o runs/slurm/fastevo_dr_%A_%a.out scripts/fastevo_dr_job.sh run)
js=$(sbatch --parsable --export=ALL -p mit_normal --cpus-per-task=2 --mem=8G -t 00:15:00 -J fastevo-dr-sum \
     --dependency=afterany:$ja -o runs/slurm/fastevo_dr_summary_%j.out scripts/fastevo_dr_job.sh summary)
echo "runs $ja ($VARIANTS x $SEEDS seeds, ${BUDGET_MIN}-min budget, gres $GRES, limit $LIM min) -> summary $js"
echo "When done:  cat runs/fastevo_dr_compare.txt"
