#!/bin/bash
# One step of the quantization / sparsity pipeline. Submitted by scripts/submit_levels.sh; not run by hand.
#   levels_job.sh build|check|smoke|gradcheck|run|summary  quant|sparse
#   run: array task i -> seed i / (number of variants), variant from $VARIANTS (default "A D DR DS")
set -eo pipefail
MODE=$1; DOMAIN=$2
cd "$SLURM_SUBMIT_DIR"
module load miniforge
eval "$(conda shell.bash hook)"
conda activate evopress
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf_cache}
export TOKENIZERS_PARALLELISM=false
MODEL=${MODEL:-mistralai/Mistral-7B-v0.3}
MNAME=$(basename $MODEL)
DB_ROOT=${DB_ROOT:?}
OUT=${OUT:-runs/levels}
QUANT_DB=$DB_ROOT/quant/$MNAME/3bit          # quant.py appends <model>/<calibration bits>bit
SPARSE_DB=$DB_ROOT/sparse/$MNAME
if [ "$DOMAIN" = quant ]; then DB=$QUANT_DB; else DB=$SPARSE_DB; fi
echo "[$MODE $DOMAIN] host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) start=$(date)"

LIN='.*layers.*((q|k|v|o|gate|up|down)_proj)$'
pre_block_modules () {
python - "$MODEL" <<'PY'
import sys
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM
with init_empty_weights():
    m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(sys.argv[1]))
print("model.embed_tokens model.rotary_emb" if hasattr(m.model, "rotary_emb") else "model.embed_tokens")
PY
}

case $MODE in
build)
    PRE=$(pre_block_modules)
    if [ "$DOMAIN" = quant ]; then
        torchrun --standalone --nproc-per-node=1 quant.py \
            --model_name_or_path $MODEL --quantizable_modules "$LIN" \
            --pre_block_modules $PRE --block_modules model.layers --post_block_modules model.norm lm_head \
            --calibration_data fineweb_edu --calibration_tokens ${CALIB_TOKENS_DB:-1048576} --calibration_sequence_length 2048 \
            --bitwidth_options ${QUANT_BITS:-2 3 4 5} --calibration_bitwidth 3 --group_size 128 --perchannel \
            --low_cpu_mem_usage --cpu_offload_modules --cpu_offload_activations --verbose \
            --dtype float16 --attn_implementation sdpa --save_dir $DB_ROOT/quant
    else
        torchrun --standalone --nproc-per-node=1 prune.py \
            --model_name_or_path $MODEL --prunable_modules "$LIN" \
            --pre_block_modules $PRE --block_modules model.layers \
            --calibration_data fineweb_edu --calibration_tokens ${CALIB_TOKENS_DB:-1048576} --calibration_sequence_length 2048 \
            --sparsity ${SPARSITY:-0.5} --num_levels ${SPARSE_LEVELS:-3} \
            --low_cpu_mem_usage --cpu_offload_modules --cpu_offload_activations --verbose \
            --dtype float16 --attn_implementation sdpa --save_dir $SPARSE_DB
    fi
    du -sh $DB ;;
check)
    python scripts/check_db.py --space $DOMAIN --weights_path $DB --model_name_or_path $MODEL ;;
smoke)
    mkdir -p $OUT/smoke
    for V in DR DS; do
        EXTRA="--restart_patience 4"; [ $V = DS ] && EXTRA="--anneal --anneal_p0 $ANNEAL_P0 --anneal_p1 $ANNEAL_P1"
        python evo_level_search.py --space $DOMAIN --weights_path $DB --model_name_or_path $MODEL --use_fast_tokenizer \
            --forward_budget 8000 --archive_every 2 --heldout_every 2 --eval_datasets wikitext2 \
            --prefix_cache --surrogate $EXTRA --seed 0 --stats_path $OUT/smoke/${DOMAIN}_${V}.json
    done ;;
gradcheck)
    python scripts/check_grad_surrogate.py --space $DOMAIN --weights_path $DB --model_name_or_path $MODEL --out $OUT ;;
run)
    read -ra VLIST <<< "${VARIANTS:-A D DR DS}"
    NV=${#VLIST[@]}
    SEED=$((SLURM_ARRAY_TASK_ID / NV)); V=${VLIST[$((SLURM_ARRAY_TASK_ID % NV))]}
    GRAD_MODE=$(python -c "import json; print(json.load(open('$OUT/grad_check_$DOMAIN.json'))['best_mode'])" 2>/dev/null || echo regression)
    GRAD="--surrogate --surrogate_type grad --grad_mode $GRAD_MODE"
    case $V in
        DG)  NAME=DG_pop1_gradsurr;         FLAGS="$GRAD --archive_every 0" ;;
        DGA) NAME=DGA_pop1_gradsurr_archive; FLAGS="$GRAD --archive_every 10" ;;
        # explicit second-order predictor (first order + self-calibrated curvature), independent of the gate's pick
        DGP)  NAME=DGP_pop1_gradsurr_prior;          FLAGS="--surrogate --surrogate_type grad --grad_mode prior --archive_every 0" ;;
        DGPA) NAME=DGPA_pop1_gradsurr_prior_archive; FLAGS="--surrogate --surrogate_type grad --grad_mode prior --archive_every 10" ;;
        # equal-wall-clock baselines: same flags as A / D, run with a larger FORWARD_BUDGET (scripts/submit_eqtime.sh)
        AT) NAME=A_pop1_eqtime;         FLAGS="--archive_every 0" ;;
        DT) NAME=D_pop1_surr_eqtime;    FLAGS="--surrogate --archive_every 0" ;;
        A)  NAME=A_pop1;                FLAGS="--archive_every 0" ;;
        D)  NAME=D_pop1_surr;           FLAGS="--surrogate --archive_every 0" ;;
        DR) NAME=DR_pop1_surr_restart;  FLAGS="--surrogate --archive_every 10 --restart_patience 20" ;;
        DS) NAME=DS_pop1_surr_anneal;   FLAGS="--surrogate --archive_every 10 --anneal --anneal_p0 $ANNEAL_P0 --anneal_p1 $ANNEAL_P1" ;;
    esac
    if [ -n "$FORWARD_BUDGET" ]; then BUDGET="--forward_budget $FORWARD_BUDGET"; else BUDGET="--time_budget_min 10"; fi
    mkdir -p $OUT/$DOMAIN
    echo "seed=$SEED variant=$V $BUDGET"
    python evo_level_search.py --space $DOMAIN --weights_path $DB --model_name_or_path $MODEL --use_fast_tokenizer \
        --prefix_cache $BUDGET $FLAGS --seed $SEED --stats_path $OUT/$DOMAIN/${NAME}_seed$SEED.json ;;
summary)
    {
    for D in quant sparse; do
        [ -d $OUT/$D ] || continue
        echo; echo "######################## $D ########################"
        python scripts/compare_methods.py $OUT/$D/*_seed*.json
        python scripts/paired_compare.py $OUT/$D
        python scripts/check_plateau_seeds.py $OUT/$D
        python scripts/levels_report.py $OUT/$D
    done
    } 2>&1 | tee $OUT/summary.txt ;;
*) echo "unknown mode $MODE"; exit 1 ;;
esac
echo "[$MODE $DOMAIN] done $(date)"
