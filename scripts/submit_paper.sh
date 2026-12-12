#!/bin/bash
# Depth pruning in the paper setting: A, D, DR x 5 seeds, 45-min search budget, pinned to L40S GPUs when the
# cluster names them (so time budgets mean the same work, and Akash's L40S runs are on the same scale).
#
#   cd ~/EvoPress && bash scripts/submit_paper.sh          (options: VARIANTS="A D DR AR", SEEDS=5, BUDGET_MIN=45)
set -eo pipefail
cd "$(dirname "$0")/.."
export VARIANTS=${VARIANTS:-"A D DR"} BUDGET_MIN=${BUDGET_MIN:-45}
SEEDS=${SEEDS:-5}
mkdir -p runs/slurm
# pin the GPU type if the partitions offer L40S under a gres name
GRES="gpu:1"
for P in mit_normal_gpu mit_preemptable; do
    T=$(sinfo -h -p $P -o %G 2>/dev/null | tr ',' '\n' | grep -io 'gpu:l40s' | head -1)
    [ -n "$T" ] && { GRES="$T:1"; break; }
done
[ "$GRES" = "gpu:1" ] && echo "note: no L40S gres name found; GPU type not pinned (each run records its GPU)"
# time limit: search budget + ~45 min for loading, held-out checks, final pick and evaluation; capped by partitions
to_min () { local t=$1 d=0; [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }; IFS=: read -r a b c <<< "$t";
            [ -z "$c" ] && { c=$b; b=$a; a=0; }; echo $(( d*1440 + 10#$a*60 + 10#$b )); }
LIM=$((BUDGET_MIN + 75))
for P in mit_normal_gpu mit_preemptable; do
    L=$(sinfo -h -p $P -o %l 2>/dev/null | head -1)
    [ -n "$L" ] && [ "$L" != infinite ] && [ "$(to_min $L)" -lt $LIM ] && LIM=$(to_min $L)
done
NV=$(wc -w <<< "$VARIANTS")
ja=$(sbatch --parsable --export=ALL -p mit_normal_gpu,mit_preemptable --requeue --gres=$GRES --cpus-per-task=8 --mem=128G \
     -t $LIM -J paper-depth --array=0-$((NV * SEEDS - 1)) -o runs/slurm/paper_%A_%a.out scripts/paper_job.sh run)
js=$(sbatch --parsable --export=ALL -p mit_normal --cpus-per-task=2 --mem=8G -t 00:15:00 -J paper-summary \
     --dependency=afterany:$ja -o runs/slurm/paper_summary_%j.out scripts/paper_job.sh summary)
echo "runs $ja ($VARIANTS x $SEEDS seeds, ${BUDGET_MIN}-min budget, gres $GRES, limit $LIM min) -> summary $js"
echo "When done:  cat runs/paper_${BUDGET_MIN}min/summary.txt"
