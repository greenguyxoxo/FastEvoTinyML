#!/bin/bash
# Queue the whole quantization + sparsity experiment as ONE chain of Slurm jobs, then walk away:
#   build databases (quant and sparse in parallel) -> correctness check -> smoke run -> 4 variants x SEEDS runs -> summary
# Each step starts only if the previous one succeeded; a failure cancels everything downstream.
#
#   cd ~/EvoPress && bash scripts/submit_levels.sh
#   (optional) MODEL=... DB_ROOT=... SEEDS=5 DOMAINS="quant sparse" bash scripts/submit_levels.sh
# When it finishes: cat runs/levels/summary.txt
set -eo pipefail
cd "$(dirname "$0")/.."
export MODEL=${MODEL:-mistralai/Mistral-7B-v0.3}
export DB_ROOT=${DB_ROOT:-$HOME/orcd/scratch/evopress_db}
export OUT=${OUT:-runs/levels}
SEEDS=${SEEDS:-5}
DOMAINS=${DOMAINS:-"quant sparse"}
MNAME=$(basename $MODEL)
mkdir -p runs/slurm $OUT "$DB_ROOT"

# --- compute budget: same block-forward budget as the depth DR/DS comparison (10 minutes' worth of DR in v3)
export FORWARD_BUDGET=${FORWARD_BUDGET:-$(python - <<'PY'
import glob, json, statistics
v = [json.load(open(p))["summary"]["layer_forwards_executed"] for p in glob.glob("runs/v3_20min/DR_pop1_surr_restart_seed*.json")]
print(int(statistics.mean(v) / 2) if v else "")
PY
)}
# --- annealing: the depth schedule (T 0.06 -> 0.015) expressed as acceptance probabilities of a typical worse move
read ANNEAL_P0 ANNEAL_P1 <<< "$(python - <<'PY'
import glob, json, math, statistics
d = [t["anneal"]["delta"] for p in glob.glob("runs/v4/DS_pop1_surr_anneal_seed*.json")
     for t in json.load(open(p))["trajectory"] if t.get("anneal") and t["anneal"]["delta"] > 0]
if d:
    m = statistics.median(d)
    p0 = min(0.9, math.exp(-m / 0.06))
    p1 = min(p0, max(1e-4, math.exp(-m / 0.015)))
    print(f"{p0:.4f} {p1:.4f}")
else:
    print("0.3 0.02")
PY
)"
export ANNEAL_P0 ANNEAL_P1
echo "model=$MODEL  databases in $DB_ROOT  results in $OUT"
echo "forward budget per run: ${FORWARD_BUDGET:-none (10-minute time budget)}"
echo "annealing: accept a typical worse move with p=$ANNEAL_P0 at the start, p=$ANNEAL_P1 at the end (from runs/v4 DS)"

# --- disk space check for databases still to build
need=0
for D in $DOMAINS; do
    [ $D = quant ] && DB=$DB_ROOT/quant/$MNAME/3bit || DB=$DB_ROOT/sparse/$MNAME
    if ! python -c "import json,sys; sys.exit(0 if json.load(open('$DB/db_check.json'))['passed'] else 1)" 2>/dev/null; then
        [ $D = quant ] && need=$((need + 65)) || need=$((need + 110))
    fi
done
free=$(df -BG --output=avail "$DB_ROOT" | tail -1 | tr -dc 0-9)
echo "disk: ~${need} GB needed for databases, ${free} GB free on the filesystem of $DB_ROOT"
if [ "$need" -gt 0 ] && [ "$free" -lt "$need" ] && [ -z "$SKIP_DISK_CHECK" ]; then
    echo "Not enough space. Set DB_ROOT to a larger location (e.g. scratch) and rerun."; exit 1
fi

# --- time limits: never ask for more than a partition allows (limits differ between clusters and change over time)
to_min () {  # Slurm time (D-HH:MM:SS, HH:MM:SS, MM:SS, MM, UNLIMITED) -> minutes
    python - "$1" <<'PY'
import sys
t = sys.argv[1].strip()
if t in ("", "UNLIMITED", "infinite", "n/a"):
    print(10**9); sys.exit()
d, _, rest = t.partition("-") if "-" in t else ("0", "", t)
parts = [int(x) for x in rest.split(":")]
h, m, s = ([0] * (3 - len(parts)) + parts) if len(parts) > 1 else (0, parts[0], 0)
print(int(d) * 1440 + h * 60 + m + (1 if s else 0))
PY
}
limit () {  # limit PARTITIONS WANTED_MINUTES -> HH:MM:00 capped at the smallest MaxTime among the partitions
    local cap=1000000000 p m
    for p in ${1//,/ }; do
        m=$(to_min "$(sinfo -h -p $p -o %l 2>/dev/null | head -1)")
        [ "$m" -lt "$cap" ] && cap=$m
    done
    local want=$2; [ "$want" -gt "$cap" ] && want=$cap
    printf "%02d:%02d:00" $((want / 60)) $((want % 60))
}
T_BUILD=$(limit mit_normal_gpu ${BUILD_MINUTES:-480})
T_CHECK=$(limit mit_normal_gpu 60)
T_SMOKE=$(limit mit_normal_gpu,mit_preemptable 60)
T_RUN=$(limit mit_normal_gpu,mit_preemptable 90)
T_SUM=$(limit mit_normal 20)
echo "time limits used: build $T_BUILD, check $T_CHECK, smoke $T_SMOKE, runs $T_RUN, summary $T_SUM"
if [ "$(to_min $T_BUILD)" -lt 240 ]; then
    echo "note: database builds are capped at $T_BUILD; using fewer calibration tokens (512K) so they fit."
    export CALIB_TOKENS_DB=${CALIB_TOKENS_DB:-524288}
fi

S="sbatch --parsable --kill-on-invalid-dep=yes --export=ALL"
GPU="--gres=gpu:1 --cpus-per-task=8"
RUN_IDS=()
for D in $DOMAINS; do
    [ $D = quant ] && DB=$DB_ROOT/quant/$MNAME/3bit || DB=$DB_ROOT/sparse/$MNAME
    if python -c "import json,sys; sys.exit(0 if json.load(open('$DB/db_check.json'))['passed'] else 1)" 2>/dev/null; then
        echo "$D: database already built and checked, skipping build"
        DEP=""
    else
        jb=$($S -p mit_normal_gpu $GPU --mem=128G -t $T_BUILD -J lv-build-$D -o runs/slurm/lv_build_${D}_%j.out scripts/levels_job.sh build $D)
        jc=$($S -p mit_normal_gpu $GPU --mem=64G -t $T_CHECK -J lv-check-$D --dependency=afterok:$jb -o runs/slurm/lv_check_${D}_%j.out scripts/levels_job.sh check $D)
        DEP="--dependency=afterok:$jc"
        echo "$D: build $jb -> check $jc"
    fi
    js=$($S -p mit_normal_gpu,mit_preemptable --requeue $GPU --mem=128G -t $T_SMOKE -J lv-smoke-$D $DEP -o runs/slurm/lv_smoke_${D}_%j.out scripts/levels_job.sh smoke $D)
    ja=$($S -p mit_normal_gpu,mit_preemptable --requeue $GPU --mem=128G -t $T_RUN -J lv-run-$D --dependency=afterok:$js \
         --array=0-$((4 * SEEDS - 1)) -o runs/slurm/lv_run_${D}_%A_%a.out scripts/levels_job.sh run $D)
    echo "$D: smoke $js -> runs $ja (array of $((4 * SEEDS)))"
    RUN_IDS+=($ja)
done
DEPS=$(IFS=:; echo "${RUN_IDS[*]}")
jsum=$($S -p mit_normal --cpus-per-task=2 --mem=8G -t $T_SUM -J lv-summary --dependency=afterany:$DEPS -o runs/slurm/lv_summary_%j.out scripts/levels_job.sh summary all)
echo "summary $jsum (runs after all searches finish)"
echo
echo "Watch:   squeue -u \$USER"
echo "Result:  cat $OUT/summary.txt   (written when everything is done)"
