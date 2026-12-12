#!/bin/bash
# One Slurm task of the base-EvoPress vs Akash-FastEvo comparison (submitted by scripts/submit_akash.sh).
#   run:     array task i -> seed i % SEEDS, setting from $SETTINGS; runs BOTH methods back to back on the
#            same GPU (order alternates by seed), so every seed's speedup is measured on one machine.
#   summary: paired comparison of everything finished.
set -eo pipefail
MODE=$1
cd "$SLURM_SUBMIT_DIR"
module load miniforge
eval "$(conda shell.bash hook)"
conda activate evopress
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf_cache}
export TOKENIZERS_PARALLELISM=false EVAL_EVERY=none
AK_DIR=${AK_DIR:-$HOME/fastevo-akash}
MODEL=${MODEL:-mistralai/Mistral-7B-v0.3}
SPARSITY=${SPARSITY:-0.375}
# Akash's final configuration (his poster: "refresh8_race_halve12_min1024", 3.0-3.5x vs EvoPress)
FAST_FLAGS="--prefix_cache --fast_eval --refresh_every 8 --race_z 2.5 --race_min_docs 4 --halve_keep 12 --halve_min_tokens 1024"
# our short depth benchmark: 2K-token calibration sequences, selection on 2K / 8K tokens (eval stays at 8K)
SHORT_FLAGS="--calibration_sequence_length 2048 --tokens_per_selection 2048 8192"

case $MODE in
run)
    read -ra SLIST <<< "${SETTINGS:-paper short}"
    SEEDS=${SEEDS:-5}
    SEED=$((SLURM_ARRAY_TASK_ID % SEEDS)); SETTING=${SLIST[$((SLURM_ARRAY_TASK_ID / SEEDS))]}
    GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    echo "seed=$SEED setting=$SETTING sparsity=$SPARSITY host=$(hostname) gpu=$GPU commit=$(git -C $AK_DIR rev-parse --short HEAD)"
    EXTRA=""; [ "$SETTING" = short ] && EXTRA="$SHORT_FLAGS"
    ORDER="base fast"; [ $((SEED % 2)) = 1 ] && ORDER="fast base"
    for M in $ORDER; do
        TAG=akash_${M}_${SETTING}
        OUTD=$AK_DIR/runs/$TAG/$(basename $MODEL)/sparsity_$SPARSITY/seed_$SEED
        if grep -q '"event": "final"' $OUTD/log.jsonl 2>/dev/null; then echo "$TAG seed $SEED already done"; continue; fi
        FLAGS=$EXTRA; [ $M = fast ] && FLAGS="$EXTRA $FAST_FLAGS"
        echo "$(date +%T) $TAG: $FLAGS"
        RUN_TAG=$TAG bash $AK_DIR/scripts/run_drop_search_baseline.sh $SPARSITY $SEED $MODEL $FLAGS
        mkdir -p $OUTD && echo "$GPU" > $OUTD/gpu.txt
        tail -4 $OUTD/stdout.log
    done ;;
summary)
    python scripts/compare_akash.py $AK_DIR/runs --sparsity $SPARSITY --model $(basename $MODEL) | tee runs/akash_compare.txt ;;
esac
