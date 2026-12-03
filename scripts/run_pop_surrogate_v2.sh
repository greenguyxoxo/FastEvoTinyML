#!/bin/bash
# Equal-time A/B/C comparison, v2: larger calibration set, held-out KL, restart on stall (all variants).
#   A  original EvoPress:      1 parent,  survivors 2 -> 1
#   B  larger population:      4 parents, survivors 4 -> 4
#   C  population + surrogate: 4 parents, survivors 4 -> 4, surrogate picks 32 of a 128 pool
#   D  surrogate only:         1 parent,  survivors 2 -> 1, surrogate picks 32 of a 128 pool
#
#   VARIANTS="A B C D" chooses which to run (default: A B C), e.g. VARIANTS=D for D only.
#
#   BUDGET_MIN=10 SEED=0 bash scripts/run_pop_surrogate_v2.sh
#   python scripts/compare_methods.py runs/pop_surrogate_v2/*_seed0.json
#
# Needs ~30 GB of CPU RAM for the stored target logits (use sbatch_pop_surrogate_v2.sh if unsure).
set -eo pipefail
MODEL=${MODEL:-"mistralai/Mistral-7B-v0.3"}
SEED=${SEED:-0}
BUDGET_MIN=${BUDGET_MIN:-10}
POOL=${POOL:-128}
CALIB_TOKENS=${CALIB_TOKENS:-131072}   # was 16384 in v1
HELDOUT_TOKENS=${HELDOUT_TOKENS:-32768}
PATIENCE=${PATIENCE:-15}               # generations without a new best before restarting (0 = off)
RESTART_SWAPS=${RESTART_SWAPS:-4}
OUT=${OUT:-"runs/pop_surrogate_v2"}
mkdir -p $OUT

COMMON="--model_name_or_path $MODEL --sparsity 0.375 --calibration_data fineweb_edu \
    --calibration_tokens $CALIB_TOKENS --calibration_sequence_length 2048 \
    --heldout_tokens $HELDOUT_TOKENS --heldout_every 10 \
    --restart_patience $PATIENCE --restart_swaps $RESTART_SWAPS \
    --no_eval --eval_datasets wikitext2 --eval_sequence_length 2048 \
    --generations 100000 --time_budget_min $BUDGET_MIN \
    --offspring 32 --initially_generated 64 --initial_tokens 2048 --tokens_per_selection 2048 8192 \
    --fitness_fn kl --use_fast_tokenizer --dtype float16 --attn_implementation ${ATTN:-sdpa} \
    --seed $SEED --prefix_cache"

run () {
    echo "=== $1 (seed $SEED, ${BUDGET_MIN} min) ==="
    python evo_drop_search.py $COMMON ${@:2} --stats_path $OUT/$1_seed$SEED.json 2>&1 | tee $OUT/$1_seed$SEED.log
}
VARIANTS=${VARIANTS:-"A B C"}
for v in $VARIANTS; do
    case $v in
        A) run A_pop1        --population_size 1 --survivors_per_selection 2 1 ;;
        B) run B_pop4        --population_size 4 --survivors_per_selection 4 4 ;;
        C) run C_pop4_surr   --population_size 4 --survivors_per_selection 4 4 --surrogate --surrogate_pool $POOL ;;
        D) run D_pop1_surr   --population_size 1 --survivors_per_selection 2 1 --surrogate --surrogate_pool $POOL ;;
        *) echo "unknown variant $v"; exit 1 ;;
    esac
done

python scripts/compare_methods.py $OUT/*_seed$SEED.json | tee $OUT/compare_seed$SEED.txt
