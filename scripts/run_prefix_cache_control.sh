#!/bin/bash
# Control run: prefix-cache code path with skipping disabled. Run after run_drop_search_prefix_cache.sh with the same SMOKE/SEED/MODEL.
#   SMOKE=1 bash scripts/run_prefix_cache_control.sh
set -eo pipefail
MODEL=${MODEL:-"mistralai/Mistral-7B-v0.3"}; SEED=${SEED:-0}; OUT=${OUT:-"runs/prefix_cache"}; SPARSITY=0.375
if [ "${SMOKE:-0}" = "1" ]; then
    SEQUENCE_LENGTH=2048; CALIB_TOKENS=16384; GENERATIONS=10; TOKENS_PER_SELECTION="2048 8192"
else
    SEQUENCE_LENGTH=8192; CALIB_TOKENS=131072
    GENERATIONS=$(awk "BEGIN {print int(($SPARSITY*32)*(32-($SPARSITY*32))/1.5)}"); TOKENS_PER_SELECTION="2048 32768"
fi
python evo_drop_search.py --model_name_or_path $MODEL --sparsity $SPARSITY --calibration_data fineweb_edu \
    --calibration_tokens $CALIB_TOKENS --calibration_sequence_length $SEQUENCE_LENGTH --no_eval --eval_datasets wikitext2 \
    --eval_sequence_length $SEQUENCE_LENGTH --population_size 1 --generations $GENERATIONS --offspring 32 \
    --initially_generated 64 --initial_tokens 2048 --survivors_per_selection 2 1 --tokens_per_selection $TOKENS_PER_SELECTION \
    --fitness_fn kl --use_fast_tokenizer --dtype float16 --attn_implementation ${ATTN:-sdpa} --seed $SEED \
    --prefix_cache_no_skip --stats_path $OUT/control_seed$SEED.json 2>&1 | tee $OUT/control_seed$SEED.log
echo "=== control vs prefix cache (isolates caching) ==="
python scripts/compare_prefix_cache.py $OUT/control_seed$SEED.json $OUT/cache_seed$SEED.json | tee $OUT/compare_control_seed$SEED.txt
echo "=== baseline vs control (empty_cache / code-path overhead) ==="
python scripts/compare_prefix_cache.py $OUT/base_seed$SEED.json $OUT/control_seed$SEED.json
