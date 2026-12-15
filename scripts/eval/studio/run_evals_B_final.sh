#!/usr/bin/env bash
# Instance B (respun, disk PRESERVED) — RESUME 360M raw ONLY.
# 360M sft_low already DONE on B. 360M raw was ~wave 1/7 when B stopped; its partial checkpoints are
# on B's preserved disk, so per-artifact resume skips what's done and continues.
# Launch:  nohup bash ~/run_evals_B_final.sh > ~/run_evals_B_final.out 2>&1 & disown
set -uo pipefail
cd ~/eval_out
LOG=~/evals_B_final_$(date +%Y%m%d_%H%M%S).log
GPUS=0,1,2,3,4,5,6,7
log(){ echo "===== $(date -u) $* =====" | tee -a "$LOG"; }

run(){
  local model="$1" arm="$2" region="$3" label="$4"
  log "START $label (model=$model arm=$arm region=$region)"
  for attempt in 1 2 3; do
    echo "--- $label attempt $attempt ---" | tee -a "$LOG"
    AWS_DEFAULT_REGION="$region" python run_all_evals.py \
      --model "$model" --arm "$arm" --run-label "$label" \
      --full-sweep --sweep-stride 2 --decodes greedy --cleanup-checkpoints \
      --gpus "$GPUS" >> "$LOG" 2>&1 && break
    echo "--- $label attempt $attempt failed; retry in 120s ---" | tee -a "$LOG"; sleep 120
  done
  log "DONE $label"
}

run 360M raw us-east-2 raw_360m

log "ALL DONE (instance B - 360M raw only). log: $LOG"
