#!/bin/bash
# Baseline vs prefix-cached EvoPress depth-pruning search, same seed.
#
#   SMOKE=1 bash scripts/run_drop_search_prefix_cache.sh   # ~minutes: few generations, short sequences
#   bash scripts/run_drop_search_prefix_cache.sh           # paper settings (Mistral-7B-v0.3, 12/32 blocks)
#
# Then: python scripts/compare_prefix_cache.py $OUT/base_seed$SEED.json $OUT/cache_seed$SEED.json
set -eo pipefail

MODEL=${MODEL:-"mistralai/Mistral-7B-v0.3"}
SEED=${SEED:-0}
OUT=${OUT:-"runs/prefix_cache"}
SPARSITY=0.375 # 12 of 32 blocks
mkdir -p $OUT

if [ "${SMOKE:-0}" = "1" ]; then
    SEQUENCE_LENGTH=2048; CALIB_TOKENS=16384; GENERATIONS=10
    TOKENS_PER_SELECTION="2048 8192"
else
    SEQUENCE_LENGTH=8192; CALIB_TOKENS=131072
    GENERATIONS=$(awk "BEGIN {print int(($SPARSITY*32)*(32-($SPARSITY*32))/1.5)}")
    TOKENS_PER_SELECTION="2048 32768"
fi

COMMON="--model_name_or_path $MODEL \
    --sparsity $SPARSITY \
    --calibration_data fineweb_edu \
    --calibration_tokens $CALIB_TOKENS \
    --calibration_sequence_length $SEQUENCE_LENGTH \
    --no_eval --eval_datasets wikitext2 \
    --eval_sequence_length $SEQUENCE_LENGTH \
    --population_size 1 \
    --generations $GENERATIONS \
    --offspring 32 \
    --initially_generated 64 \
    --initial_tokens 2048 \
    --survivors_per_selection 2 1 \
    --tokens_per_selection $TOKENS_PER_SELECTION \
    --fitness_fn kl \
    --use_fast_tokenizer \
    --dtype float16 \
    --attn_implementation ${ATTN:-sdpa} \
    --seed $SEED"

echo "=== baseline (seed $SEED, $GENERATIONS generations) ==="
python evo_drop_search.py $COMMON --stats_path $OUT/base_seed$SEED.json 2>&1 | tee $OUT/base_seed$SEED.log

echo "=== prefix cache (seed $SEED) ==="
python evo_drop_search.py $COMMON --prefix_cache ${EXTRA:-} --stats_path $OUT/cache_seed$SEED.json 2>&1 | tee $OUT/cache_seed$SEED.log

python scripts/compare_prefix_cache.py $OUT/base_seed$SEED.json $OUT/cache_seed$SEED.json | tee $OUT/compare_seed$SEED.txt
