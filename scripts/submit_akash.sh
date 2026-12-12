#!/bin/bash
# Base EvoPress vs Akash's FastEvo on our depth-pruning benchmark (Mistral-7B-v0.3, 37.5% of sublayers),
# 5 seeds, in two settings: "paper" (his and the paper's: 8K sequences, selection on 2K / 32K tokens) and
# "short" (ours: 2K sequences, selection on 2K / 8K). Each task runs both methods on the same GPU.
#
#   cd ~/EvoPress && bash scripts/setup_akash.sh && bash scripts/submit_akash.sh
#   options: SETTINGS="paper" (one setting only), SEEDS=3, SPARSITY=0.25
set -eo pipefail
cd "$(dirname "$0")/.."
export AK_DIR=${AK_DIR:-$HOME/fastevo-akash} SETTINGS=${SETTINGS:-"paper short"} SEEDS=${SEEDS:-5} SPARSITY=${SPARSITY:-0.375}
[ -f "$AK_DIR/scripts/run_drop_search_baseline.sh" ] || { echo "run scripts/setup_akash.sh first"; exit 1; }
mkdir -p runs/slurm
# time limit: 150 min, capped by both partitions' maximum
to_min () { local t=$1 d=0; [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }; IFS=: read -r a b c <<< "$t";
            [ -z "$c" ] && { c=$b; b=$a; a=0; }; echo $(( d*1440 + 10#$a*60 + 10#$b )); }
LIM=150
for P in mit_normal_gpu mit_preemptable; do
    L=$(sinfo -h -p $P -o %l 2>/dev/null | head -1)
    [ -n "$L" ] && [ "$L" != infinite ] && [ "$(to_min $L)" -lt $LIM ] && LIM=$(to_min $L)
done
NS=$(wc -w <<< "$SETTINGS")
ja=$(sbatch --parsable --export=ALL -p mit_normal_gpu,mit_preemptable --requeue --gres=gpu:1 --cpus-per-task=8 --mem=96G \
     -t $LIM -J akash-cmp --array=0-$((NS * SEEDS - 1)) -o runs/slurm/akash_cmp_%A_%a.out scripts/akash_job.sh run)
js=$(sbatch --parsable --export=ALL -p mit_normal --cpus-per-task=2 --mem=8G -t 00:15:00 -J akash-summary \
     --dependency=afterany:$ja -o runs/slurm/akash_summary_%j.out scripts/akash_job.sh summary)
echo "runs $ja ($SETTINGS x $SEEDS seeds, both methods per task, limit $LIM min) -> summary $js"
echo "When done:  cat runs/akash_compare.txt"
