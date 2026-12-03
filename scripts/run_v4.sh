#!/bin/bash
# One variant, one seed (so variants of a seed run as separate, parallel jobs).
#   DR  1 parent + surrogate + restarts + archive
#   DS  1 parent + surrogate + simulated annealing + archive (no restarts)
#
#   VARIANT=DS SEED=0 FORWARD_BUDGET=1200000 bash scripts/run_v4.sh
# Budget: FORWARD_BUDGET (block forwards, equal work on any GPU) if set, else BUDGET_MIN (wall-clock minutes).
set -eo pipefail
MODEL=${MODEL:-"mistralai/Mistral-7B-v0.3"}
VARIANT=${VARIANT:?set VARIANT=DR or DS}
SEED=${SEED:-0}
OUT=${OUT:-"runs/v4"}
POOL=${POOL:-128}
T0=${T0:-0.06}; TEND=${TEND:-0.015}; COOL_FRAC=${COOL_FRAC:-0.6}
PATIENCE=${PATIENCE:-20}
mkdir -p $OUT
if [ -n "$FORWARD_BUDGET" ]; then BUDGET="--forward_budget $FORWARD_BUDGET"; else BUDGET="--time_budget_min ${BUDGET_MIN:-10}"; fi

COMMON="--model_name_or_path $MODEL --sparsity 0.375 --calibration_data fineweb_edu \
    --calibration_tokens 131072 --calibration_sequence_length 2048 \
    --heldout_tokens 32768 --heldout_every 10 \
    --no_eval --eval_datasets wikitext2 c4 --eval_sequence_length 2048 \
    --generations 100000 $BUDGET \
    --offspring 32 --initially_generated 64 --initial_tokens 2048 --tokens_per_selection 2048 8192 \
    --population_size 1 --survivors_per_selection 2 1 \
    --fitness_fn kl --use_fast_tokenizer --dtype float16 --attn_implementation ${ATTN:-sdpa} \
    --seed $SEED --prefix_cache --surrogate --surrogate_pool $POOL --archive_every 10 --final_top 5"

case $VARIANT in
    DR) NAME=DR_pop1_surr_restart; EXTRA="--stall_mode score --restart_mode fresh --restart_patience $PATIENCE" ;;
    DS) NAME=DS_pop1_surr_anneal;  EXTRA="--anneal --anneal_t0 $T0 --anneal_tend $TEND --anneal_cool_frac $COOL_FRAC" ;;
    *) echo "unknown VARIANT $VARIANT"; exit 1 ;;
esac
echo "=== $NAME seed $SEED ($BUDGET) ==="
python evo_drop_search.py $COMMON $EXTRA --stats_path $OUT/${NAME}_seed$SEED.json 2>&1 | tee $OUT/${NAME}_seed$SEED.log
