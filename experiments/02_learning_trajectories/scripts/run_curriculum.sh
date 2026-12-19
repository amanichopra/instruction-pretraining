#!/usr/bin/env bash
# Learning-trajectory study (Implicit Curriculum Hypothesis, Liu et al. 2026, arXiv:2604.08510).
#
# Re-trains the three arms exactly as scripts/run_experiments.sh does, with one change: an HF
# snapshot is written at a dense, early-weighted schedule of optimizer steps, and every
# snapshot is benchmarked afterwards (scripts/eval_curriculum.sh). The original runs in runs/
# are left untouched; everything here lives under runs_curriculum/s<seed>/.
#
# Each 1B-token arm is ~0.6 of an epoch of its corpus, so there are no epoch boundaries to
# checkpoint at. Snapshots are spaced like the paper's checkpoints instead: log-spaced early,
# where most skills appear, then every 250 steps (~33M tokens).
#
# Safe to re-run: every stage resumes (training from runs_curriculum/s<seed>/<arm>/ckpt,
# snapshots and evals skip what already exists).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
# the training env (the shell may have .venv-alpaca active, which has no torch)
PY="${PY:-python3}"

SEEDS="${SEEDS:-0 1}"
TOKENS="${TOKENS:-1000000000}"
SFT_STAGE_TOKENS="${SFT_STAGE_TOKENS:-50000000}"
SEQ=1024; MICRO=16; TPS=131072; LR=1.5e-3

# A/B: 7629 steps. C: 381 steps.
AB_STEPS="0,25,50,100,150,200,300,400,500,625,750,875,1000"
for s in $(seq 1250 250 7500); do AB_STEPS="$AB_STEPS,$s"; done
AB_STEPS="$AB_STEPS,7629"
C_STEPS="0,10,25,50,75,100,150,200,250,300,350,381"

mkdir -p logs
for SEED in $SEEDS; do
  OUT="runs_curriculum/s$SEED"
  COMMON="--model-id HuggingFaceTB/SmolLM2-135M --size 135m --seq-len $SEQ \
    --micro-batch $MICRO --tokens-per-step $TPS --eval-every 250 --eval-batches 25 \
    --save-every 250 --log-every 20 --seed $SEED --resume --out-dir $OUT \
    --val-bins pretrain_val=data/tokens/pretrain.val.bin sft_val=data/tokens/sft.val.bin"

  echo "######## seed $SEED  ARM A: standard pretraining ########"
  "$PY" src/train.py --run-name arm_a_pretrain \
    --train-bin data/tokens/pretrain.train.bin \
    --train-tokens "$TOKENS" --lr $LR --export-steps "$AB_STEPS" $COMMON \
    2>&1 | tee -a "logs/curr_s${SEED}_arm_a.log"

  echo "######## seed $SEED  ARM B: instruction format from scratch ########"
  "$PY" src/train.py --run-name arm_b_sft_from_scratch \
    --train-bin data/tokens/sft.train.bin --train-mask data/tokens/sft.train.mask \
    --train-tokens "$TOKENS" --lr $LR --export-steps "$AB_STEPS" $COMMON \
    2>&1 | tee -a "logs/curr_s${SEED}_arm_b.log"

  echo "######## seed $SEED  ARM C: arm A + SFT stage ########"
  "$PY" src/train.py --run-name arm_c_pretrain_then_sft \
    --train-bin data/tokens/sft.train.bin --train-mask data/tokens/sft.train.mask \
    --init-from "$OUT/arm_a_pretrain/ckpt" \
    --train-tokens "$SFT_STAGE_TOKENS" --lr 2e-4 --warmup-frac 0.03 \
    --export-steps "$C_STEPS" $COMMON \
    2>&1 | tee -a "logs/curr_s${SEED}_arm_c.log"

  echo "######## seed $SEED  benchmarking every snapshot ########"
  # non-fatal: a broken eval must not hold up the next seed's training (rerun it by hand)
  SEED=$SEED bash scripts/eval_curriculum.sh 2>&1 | tee -a "logs/curr_s${SEED}_eval.log" \
    || echo "EVAL FOR SEED $SEED FAILED; continuing"
done
echo "CURRICULUM PIPELINE COMPLETE"
