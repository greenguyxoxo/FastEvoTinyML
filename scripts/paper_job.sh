#!/bin/bash
# One Slurm task of the paper-setting depth-pruning runs (submitted by scripts/submit_paper.sh).
#   run:     array task i -> seed i / (number of variants), variant from $VARIANTS (default "A D DR")
#   summary: method table, paired comparisons, per-seed plateaus, and Akash's paper-setting runs alongside
# Paper setting (EvoPress paper, Table 12 / Akash's runs): calibration sequences up to 8K tokens,
# selection on 2K / 32K tokens, evaluation on FineWeb-Edu, WikiText-2 and C4 at 8K.
set -eo pipefail
MODE=$1
cd "$SLURM_SUBMIT_DIR"
module load miniforge
eval "$(conda shell.bash hook)"
conda activate evopress
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf_cache}
export TOKENIZERS_PARALLELISM=false
MODEL=${MODEL:-mistralai/Mistral-7B-v0.3}
BUDGET_MIN=${BUDGET_MIN:-45}
OUT=${OUT:-runs/paper_${BUDGET_MIN}min}
mkdir -p $OUT

COMMON="--model_name_or_path $MODEL --sparsity 0.375 --calibration_data fineweb_edu \
    --calibration_tokens 131072 --calibration_sequence_length 8192 \
    --heldout_tokens 32768 --heldout_every 10 \
    --no_eval --eval_datasets fineweb_edu wikitext2 c4 --eval_sequence_length 8192 \
    --generations 100000 --time_budget_min $BUDGET_MIN \
    --offspring 32 --initially_generated 64 --initial_tokens 2048 --tokens_per_selection 2048 32768 \
    --population_size 1 --survivors_per_selection 2 1 \
    --fitness_fn kl --use_fast_tokenizer --dtype float16 --attn_implementation sdpa --prefix_cache"
RESTARTS="--stall_mode score --restart_mode fresh --restart_patience 20 --archive_every 10 --final_top 5"
SURR="--surrogate --surrogate_pool 128"

case $MODE in
run)
    read -ra VLIST <<< "${VARIANTS:-A D DR}"
    NV=${#VLIST[@]}
    SEED=$((SLURM_ARRAY_TASK_ID / NV)); V=${VLIST[$((SLURM_ARRAY_TASK_ID % NV))]}
    case $V in
        A)  NAME=A_pop1;               FLAGS="" ;;
        D)  NAME=D_pop1_surr;          FLAGS="$SURR" ;;
        DR) NAME=DR_pop1_surr_restart; FLAGS="$SURR $RESTARTS" ;;
        AR) NAME=AR_pop1_restart;      FLAGS="$RESTARTS" ;;
        *) echo "unknown variant $V"; exit 1 ;;
    esac
    if [ -f $OUT/${NAME}_seed$SEED.json ]; then echo "$NAME seed $SEED already done"; exit 0; fi
    echo "$NAME seed=$SEED budget=${BUDGET_MIN}min host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date)"
    python evo_drop_search.py $COMMON $FLAGS --seed $SEED --stats_path $OUT/${NAME}_seed$SEED.json 2>&1 | tee $OUT/${NAME}_seed$SEED.log
    nvidia-smi --query-gpu=name --format=csv,noheader | head -1 > $OUT/${NAME}_seed$SEED.gpu ;;
summary)
    {
        echo "######## paper setting, ${BUDGET_MIN}-min budget: $OUT ########"
        python scripts/compare_methods.py $OUT/*_seed*.json
        python scripts/paired_compare.py $OUT
        python scripts/check_plateau_seeds.py $OUT
        echo; echo "GPUs: $(cat $OUT/*.gpu 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
        if [ -d "${AK_DIR:-$HOME/fastevo-akash}/runs" ]; then
            echo; echo "######## for reference: Akash's base EvoPress vs his FastEvo, same setting (160 generations each) ########"
            python scripts/compare_akash.py ${AK_DIR:-$HOME/fastevo-akash}/runs --sparsity 0.375 2>/dev/null \
                | sed -n '/setting: paper/,/setting: short/p' | sed '$d'
        fi
    } > $OUT/summary.txt 2>&1
    cat $OUT/summary.txt ;;
esac
