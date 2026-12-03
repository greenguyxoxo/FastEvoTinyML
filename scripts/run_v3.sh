#!/bin/bash
# v3: restarts on A (original EvoPress) and D (1 parent + surrogate). Prefix cache on everywhere.
#   A    original EvoPress, final pick among final population only
#   AR   A + fixed-slice stall detection + fresh restarts + archive every 10 generations
#   D    1 parent + surrogate (128 -> 32)
#   DR   D + the same three changes
#
#   BUDGET_MIN=20 SEED=0 bash scripts/run_v3.sh           (VARIANTS="A AR D DR" by default)
#   python scripts/compare_methods.py runs/v3_20min/*_seed*.json
#   python scripts/paired_compare.py runs/v3_20min
set -eo pipefail
MODEL=${MODEL:-"mistralai/Mistral-7B-v0.3"}
SEED=${SEED:-0}
BUDGET_MIN=${BUDGET_MIN:-20}
POOL=${POOL:-128}
CALIB_TOKENS=${CALIB_TOKENS:-131072}
HELDOUT_TOKENS=${HELDOUT_TOKENS:-32768}
PATIENCE=${PATIENCE:-20}        # generations without improvement on the fixed slice before a restart
OUT=${OUT:-"runs/v3_${BUDGET_MIN}min"}
VARIANTS=${VARIANTS:-"A AR D DR"}
mkdir -p $OUT

COMMON="--model_name_or_path $MODEL --sparsity 0.375 --calibration_data fineweb_edu \
    --calibration_tokens $CALIB_TOKENS --calibration_sequence_length 2048 \
    --heldout_tokens $HELDOUT_TOKENS --heldout_every 10 \
    --no_eval --eval_datasets wikitext2 c4 --eval_sequence_length 2048 \
    --generations 100000 --time_budget_min $BUDGET_MIN \
    --offspring 32 --initially_generated 64 --initial_tokens 2048 --tokens_per_selection 2048 8192 \
    --population_size 1 --survivors_per_selection 2 1 \
    --fitness_fn kl --use_fast_tokenizer --dtype float16 --attn_implementation ${ATTN:-sdpa} \
    --seed $SEED --prefix_cache"
RESTARTS="--stall_mode score --restart_mode fresh --restart_patience $PATIENCE --archive_every 10 --final_top 5"
SURR="--surrogate --surrogate_pool $POOL"

run () {
    echo "=== $1 (seed $SEED, ${BUDGET_MIN} min) ==="
    python evo_drop_search.py $COMMON ${@:2} --stats_path $OUT/$1_seed$SEED.json 2>&1 | tee $OUT/$1_seed$SEED.log
}
for v in $VARIANTS; do
    case $v in
        A)  run A_pop1           ;;
        AR) run AR_pop1_restart  $RESTARTS ;;
        D)  run D_pop1_surr      $SURR ;;
        DR) run DR_pop1_surr_restart $SURR $RESTARTS ;;
        *) echo "unknown variant $v"; exit 1 ;;
    esac
done
python scripts/compare_methods.py $OUT/*_seed$SEED.json | tee $OUT/compare_seed$SEED.txt
