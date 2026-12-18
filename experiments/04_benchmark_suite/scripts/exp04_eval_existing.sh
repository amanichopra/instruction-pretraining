#!/usr/bin/env bash
# Extra benchmarks for the already-trained 1B-token arms (A raw, B Instruction:/Answer:, C = A+SFT).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/home/ansh/miniforge3/bin/python3; RES=results/exp04_existing; mkdir -p $RES logs/exp04
w=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | cut -d. -f1)
[ "$w" -le 150 ] || { echo "power limit $w W > 150 W; run sudo nvidia-smi -pl 150"; exit 3; }
for x in A:runs/arm_a_pretrain/hf B:runs/arm_b_sft_from_scratch/hf C:runs/arm_c_pretrain_then_sft/hf; do
  l=${x%%:*}; m=${x#*:}
  [ -f $RES/$l.json.done ] && continue
  $PY src/evaluation/suite.py --model $m --label $l --out $RES/$l.json --bs 32 2>&1 | grep --line-buffered -v -i warn
  touch $RES/$l.json.done
done
echo "EVAL DONE $(date)"
