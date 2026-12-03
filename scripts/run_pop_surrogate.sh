#!/bin/bash
# Equal-time comparison (short setting, prefix cache on in all variants):
#   A  original EvoPress:      1 parent,  survivors 2 -> 1
#   B  larger population:      4 parents, survivors 4 -> 4
#   C  population + surrogate: 4 parents, survivors 4 -> 4, surrogate picks 32 of a 128-offspring pool
#
#   BUDGET_MIN=10 SEED=0 bash scripts/run_pop_surrogate.sh
#   python scripts/compare_methods.py runs/pop_surrogate/*_seed0.json
set -eo pipefail
MODEL=${MODEL:-"mistralai/Mistral-7B-v0.3"}
SEED=${SEED:-0}
BUDGET_MIN=${BUDGET_MIN:-10}      # search minutes per variant (selection + surrogate; excludes model load / final eval)
POOL=${POOL:-128}
OUT=${OUT:-"runs/pop_surrogate"}
mkdir -p $OUT

COMMON="--model_name_or_path $MODEL --sparsity 0.375 --calibration_data fineweb_edu \
    --calibration_tokens 16384 --calibration_sequence_length 2048 \
    --no_eval --eval_datasets wikitext2 --eval_sequence_length 2048 \
    --generations 100000 --time_budget_min $BUDGET_MIN \
    --offspring 32 --initially_generated 64 --initial_tokens 2048 --tokens_per_selection 2048 8192 \
    --fitness_fn kl --use_fast_tokenizer --dtype float16 --attn_implementation ${ATTN:-sdpa} \
    --seed $SEED --prefix_cache"

run () {  # name, extra args
    echo "=== $1 (seed $SEED, ${BUDGET_MIN} min) ==="
    python evo_drop_search.py $COMMON ${@:2} --stats_path $OUT/$1_seed$SEED.json 2>&1 | tee $OUT/$1_seed$SEED.log
}
run A_pop1        --population_size 1 --survivors_per_selection 2 1
run B_pop4        --population_size 4 --survivors_per_selection 4 4
run C_pop4_surr   --population_size 4 --survivors_per_selection 4 4 --surrogate --surrogate_pool $POOL

python scripts/compare_methods.py $OUT/A_pop1_seed$SEED.json $OUT/B_pop4_seed$SEED.json $OUT/C_pop4_surr_seed$SEED.json | tee $OUT/compare_seed$SEED.txt
