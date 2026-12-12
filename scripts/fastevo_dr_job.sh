#!/bin/bash
# One Slurm task of FastEvo vs FastEvo+DR in the paper setting (submitted by scripts/submit_fastevo_dr.sh).
#   run:     array task i -> seed i / (number of variants), variant from $VARIANTS (default "F FD FDR")
#   summary: comparison with our paper-setting runs and Akash's 160-generation runs
set -eo pipefail
MODE=$1
cd "$SLURM_SUBMIT_DIR"
module load miniforge
eval "$(conda shell.bash hook)"
conda activate evopress
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf_cache}
export TOKENIZERS_PARALLELISM=false EVAL_EVERY=none
DR_DIR=${DR_DIR:-$HOME/fastevo-dr}
MODEL=${MODEL:-mistralai/Mistral-7B-v0.3}
BUDGET_MIN=${BUDGET_MIN:-45}
# Akash's final FastEvo configuration
FAST="--prefix_cache --fast_eval --refresh_every 8 --race_z 2.5 --race_min_docs 4 --halve_keep 12 --halve_min_tokens 1024"
# same budget and held-out set as runs/paper_45min (held-out: 32K unseen FineWeb-Edu tokens)
COMMON="--generations 100000 --time_budget_min $BUDGET_MIN --heldout_tokens 32768 --heldout_every 10"
SURR="--surrogate --surrogate_pool 128"
RESTARTS="--archive_every 10 --restart_patience 20 --final_top 5"

case $MODE in
run)
    read -ra VLIST <<< "${VARIANTS:-F FD FDR}"
    NV=${#VLIST[@]}
    SEED=$((SLURM_ARRAY_TASK_ID / NV)); V=${VLIST[$((SLURM_ARRAY_TASK_ID % NV))]}
    case $V in
        F)   FLAGS="" ;;
        FD)  FLAGS="$SURR" ;;
        FDR) FLAGS="$SURR $RESTARTS" ;;
        FR)  FLAGS="$RESTARTS" ;;
        *) echo "unknown variant $V"; exit 1 ;;
    esac
    TAG=fdr_${V}_${BUDGET_MIN}min
    OUTD=$DR_DIR/runs/$TAG/$(basename $MODEL)/sparsity_0.375/seed_$SEED
    if grep -q '"event": "final"' $OUTD/log.jsonl 2>/dev/null; then echo "$TAG seed $SEED already done"; exit 0; fi
    echo "$TAG seed=$SEED host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit=$(git -C $DR_DIR rev-parse --short HEAD)"
    RUN_TAG=$TAG bash $DR_DIR/scripts/run_drop_search_baseline.sh 0.375 $SEED $MODEL $FAST $COMMON $FLAGS
    nvidia-smi --query-gpu=name --format=csv,noheader | head -1 > $OUTD/gpu.txt
    tail -5 $OUTD/stdout.log ;;
summary)
    python scripts/compare_fastevo_dr.py --dr_runs $DR_DIR/runs --budget $BUDGET_MIN \
        --ours runs/paper_${BUDGET_MIN}min --akash_runs ${AK_DIR:-$HOME/fastevo-akash}/runs | tee runs/fastevo_dr_compare.txt ;;
esac
