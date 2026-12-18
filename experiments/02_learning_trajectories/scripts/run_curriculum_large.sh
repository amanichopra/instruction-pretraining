#!/usr/bin/env bash
# Scale point for the learning-trajectory study: the same three arms, data, token budget,
# batch, schedule shape and snapshot steps as scripts/run_curriculum.sh, at ~482M params
# (preset "480m" in src/model.py; larger than Pythia-410M, the smallest model in Liu et al.).
#
# Only the size-dependent knobs change:
#   - peak LR scaled by 1/width (576 -> 1152): A/B 1.5e-3 -> 7.5e-4, C stage 2e-4 -> 1e-4
#   - micro-batch / CE chunking picked by a short memory probe (tokens/step stays 131072)
#
# Outputs: runs_curriculum_480m/s<seed>/<arm>/..., results/curriculum_480m/s<seed>/<arm>/...
# Safe to re-run: every stage resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
PY="${PY:-python3}"

SIZE="${SIZE:-480m}"
SEEDS="${SEEDS:-0}"
TOKENS="${TOKENS:-1000000000}"
SFT_STAGE_TOKENS="${SFT_STAGE_TOKENS:-50000000}"
LR="${LR:-7.5e-4}"; C_LR="${C_LR:-1e-4}"
SEQ=1024; TPS=131072
RUN_ROOT="runs_curriculum_$SIZE"; RES_ROOT="results/curriculum_$SIZE"

AB_STEPS="0,25,50,100,150,200,300,400,500,625,750,875,1000"
for s in $(seq 1250 250 7500); do AB_STEPS="$AB_STEPS,$s"; done
AB_STEPS="$AB_STEPS,7629"
C_STEPS="0,10,25,50,75,100,150,200,250,300,350,381"

mkdir -p logs
# ---- memory probe: first micro-batch/CE-chunk setting that survives a few full steps ----
if [ -z "${MICRO:-}" ]; then
  for cfg in 16:0 8:0 8:4096 4:4096; do
    m=${cfg%%:*}; c=${cfg##*:}
    echo "probe micro=$m loss_chunk=$c"
    if "$PY" src/train.py --run-name probe --out-dir "$RUN_ROOT/_probe" \
        --model-id HuggingFaceTB/SmolLM2-135M --size "$SIZE" --seq-len $SEQ \
        --train-bin data/tokens/sft.train.bin --train-mask data/tokens/sft.train.mask \
        --micro-batch "$m" --loss-chunk-tokens "$c" --tokens-per-step $TPS \
        --bench-steps 4 --log-every 1 --eval-every 100000 \
        > "logs/curr_${SIZE}_probe_${m}_${c}.log" 2>&1; then
      MICRO=$m; CHUNK=$c; break
    fi
  done
  rm -rf "$RUN_ROOT/_probe"
  [ -n "${MICRO:-}" ] || { echo "no micro-batch setting fits"; exit 1; }
fi
CHUNK="${CHUNK:-0}"
echo "using micro=$MICRO loss_chunk=$CHUNK"

for SEED in $SEEDS; do
  OUT="$RUN_ROOT/s$SEED"
  COMMON="--model-id HuggingFaceTB/SmolLM2-135M --size $SIZE --seq-len $SEQ \
    --micro-batch $MICRO --loss-chunk-tokens $CHUNK --tokens-per-step $TPS \
    --eval-every 250 --eval-batches 25 --save-every 250 --log-every 20 --seed $SEED \
    --resume --out-dir $OUT \
    --val-bins pretrain_val=data/tokens/pretrain.val.bin sft_val=data/tokens/sft.val.bin"

  echo "######## $SIZE seed $SEED  ARM A: standard pretraining ########"
  "$PY" src/train.py --run-name arm_a_pretrain \
    --train-bin data/tokens/pretrain.train.bin \
    --train-tokens "$TOKENS" --lr "$LR" --export-steps "$AB_STEPS" $COMMON \
    2>&1 | tee -a "logs/curr_${SIZE}_s${SEED}_arm_a.log"

  echo "######## $SIZE seed $SEED  ARM B: instruction format from scratch ########"
  "$PY" src/train.py --run-name arm_b_sft_from_scratch \
    --train-bin data/tokens/sft.train.bin --train-mask data/tokens/sft.train.mask \
    --train-tokens "$TOKENS" --lr "$LR" --export-steps "$AB_STEPS" $COMMON \
    2>&1 | tee -a "logs/curr_${SIZE}_s${SEED}_arm_b.log"

  echo "######## $SIZE seed $SEED  ARM C: arm A + SFT stage ########"
  "$PY" src/train.py --run-name arm_c_pretrain_then_sft \
    --train-bin data/tokens/sft.train.bin --train-mask data/tokens/sft.train.mask \
    --init-from "$OUT/arm_a_pretrain/ckpt" \
    --train-tokens "$SFT_STAGE_TOKENS" --lr "$C_LR" --warmup-frac 0.03 \
    --export-steps "$C_STEPS" $COMMON \
    2>&1 | tee -a "logs/curr_${SIZE}_s${SEED}_arm_c.log"

  echo "######## $SIZE seed $SEED  benchmarking every snapshot ########"
  SEED=$SEED RUN_ROOT=$RUN_ROOT RES_ROOT=$RES_ROOT bash scripts/eval_curriculum.sh 2>&1 \
    | tee -a "logs/curr_${SIZE}_s${SEED}_eval.log" || echo "EVAL $SIZE SEED $SEED FAILED"
done
echo "CURRICULUM $SIZE PIPELINE COMPLETE"
