#!/usr/bin/env bash
# Benchmark every snapshot of every arm for one seed (called by scripts/run_curriculum.sh and
# scripts/run_curriculum_large.sh).
# Resumable: snapshots whose <RES_ROOT>/s<seed>/<arm>/step_XXXXX.json exists are skipped.
#   SEED=0 bash scripts/eval_curriculum.sh
#   SEED=0 RUN_ROOT=runs_curriculum_480m RES_ROOT=results/curriculum_480m bash scripts/eval_curriculum.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
PY="${PY:-python3}"
SEED="${SEED:-0}"
RUN_ROOT="${RUN_ROOT:-runs_curriculum}"
RES_ROOT="${RES_ROOT:-results/curriculum}"

[ -f data/elemental/tasks.jsonl ] || "$PY" src/data/prepare_elemental.py

for arm in arm_a_pretrain arm_b_sft_from_scratch arm_c_pretrain_then_sft; do
  snaps=$(ls -d "$RUN_ROOT/s$SEED/$arm/snapshots/step_"[0-9]* 2>/dev/null | sort || true)
  if [ -z "$snaps" ]; then echo "no snapshots for $RUN_ROOT/s$SEED/$arm"; continue; fi
  echo "######## $RUN_ROOT s$SEED $arm: $(echo "$snaps" | wc -l) snapshots ########"
  # shellcheck disable=SC2086
  "$PY" src/evaluation/trajectory_eval.py --snapshots $snaps \
    --out-dir "$RES_ROOT/s$SEED/$arm" ${EVAL_ARGS:-}
done
echo "EVAL s$SEED COMPLETE"
