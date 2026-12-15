#!/usr/bin/env bash
# TEMP-1, Instance A — RESUME raw_t1 only (sft_low_t1 already done) with higher lm-eval client
# concurrency (--lm-concurrency 32; was hardcoded 4, which starves a 135M model on an H100).
# Same run-label => per-artifact _done markers make it resume, not restart.
# Launch:  nohup bash ~/run_evals_A_t1_fast.sh > ~/run_evals_A_t1_fast.out 2>&1 & disown
set -uo pipefail
cd ~/eval_out
LOG=~/evals_A_t1_fast_$(date +%Y%m%d_%H%M%S).log
GPUS=0,1,2,3,4,5,6,7
log(){ echo "===== $(date -u) $* =====" | tee -a "$LOG"; }
label=raw_t1
log "START $label (resume, lm-concurrency 32)"
for attempt in 1 2 3; do
  echo "--- $label attempt $attempt ---" | tee -a "$LOG"
  AWS_DEFAULT_REGION=us-west-2 python run_all_evals.py \
    --model 135M --arm raw --run-label "$label" \
    --full-sweep --sweep-stride 2 --decodes greedy --cleanup-checkpoints \
    --gen-temp 1.0 --skip-mc --lm-concurrency 32 \
    --gpus "$GPUS" >> "$LOG" 2>&1 && break
  echo "--- $label attempt $attempt failed; retry in 120s ---" | tee -a "$LOG"; sleep 120
done
log "DONE $label"
