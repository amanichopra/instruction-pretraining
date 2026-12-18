#!/usr/bin/env bash
# Continued pretraining of the two 135M arms: +1B tokens each (1B -> 2B total).
# Each arm restarts from its own final checkpoint (weights + AdamW state), skips the
# 7,629 steps of data it already read, re-warms to 6e-4 and cosine-decays to 1.5e-4
# (the parent's final LR). Same seed, batch, sequence length and data as the parents.
# Re-running resumes each arm from its last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/home/ansh/miniforge3/bin/python3}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
# Power guard: full-power runs have tripped the house fuse. The cap resets to 350 W on
# every reboot, so refuse to train unless `sudo nvidia-smi -pl 200` (or lower) is in place.
MAX_W="${MAX_W:-220}"
LIMIT_W=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1 | cut -d. -f1)
if [ "$LIMIT_W" -gt "$MAX_W" ]; then
  echo "GPU power limit is ${LIMIT_W} W (> ${MAX_W} W). Run: sudo nvidia-smi -pl 200" >&2; exit 1
fi
echo "GPU power limit ${LIMIT_W} W"
EXTRA="${EXTRA:-1000000000}"
COMMON="--model-id HuggingFaceTB/SmolLM2-135M --size 135m --seq-len 1024 \
  --micro-batch 16 --tokens-per-step 131072 --eval-every 500 --eval-batches 25 \
  --save-every 500 --log-every 20 --seed 0 --resume \
  --val-bins pretrain_val=data/tokens/pretrain.val.bin sft_val=data/tokens/sft.val.bin \
  --train-tokens $EXTRA --lr 6e-4 --min-lr-frac 0.25 --warmup-frac 0.02 \
  --init-optimizer --data-offset-steps 7629 --export-steps 3815,7629"

echo "######## EXTEND A (raw) $(date) ########"
$PY src/train.py --run-name arm_a_pretrain_ext2b --init-from runs/arm_a_pretrain/ckpt \
  --train-bin data/tokens/pretrain.train.bin $COMMON
echo "######## EXTEND B (instruction format) $(date) ########"
$PY src/train.py --run-name arm_b_sft_from_scratch_ext2b --init-from runs/arm_b_sft_from_scratch/ckpt \
  --train-bin data/tokens/sft.train.bin --train-mask data/tokens/sft.train.mask $COMMON
echo "EXTEND DONE $(date)"
