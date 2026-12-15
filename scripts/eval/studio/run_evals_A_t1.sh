#!/usr/bin/env bash
# TEMP-1 re-run, Instance A — 135M arms (us-west-2). Generative tasks at temp 1 (sampling); MC SKIPPED
# (temperature-agnostic, already done under temp-0 labels). New *_t1 run-labels so temp-0 data is
# preserved. Fresh sweeps (nothing to resume under _t1).
# Launch:  nohup bash ~/run_evals_A_t1.sh > ~/run_evals_A_t1.out 2>&1 & disown
set -uo pipefail
cd ~/eval_out
LOG=~/evals_A_t1_$(date +%Y%m%d_%H%M%S).log
GPUS=0,1,2,3,4,5,6,7
log(){ echo "===== $(date -u) $* =====" | tee -a "$LOG"; }
run(){
  local model="$1" arm="$2" region="$3" label="$4"
  log "START $label (model=$model arm=$arm region=$region)  [TEMP 1, skip-mc]"
  for attempt in 1 2 3; do
    echo "--- $label attempt $attempt ---" | tee -a "$LOG"
    AWS_DEFAULT_REGION="$region" python run_all_evals.py \
      --model "$model" --arm "$arm" --run-label "$label" \
      --full-sweep --sweep-stride 2 --decodes greedy --cleanup-checkpoints \
      --gen-temp 1.0 --skip-mc \
      --gpus "$GPUS" >> "$LOG" 2>&1 && break
    echo "--- $label attempt $attempt failed; retry in 120s ---" | tee -a "$LOG"; sleep 120
  done
  log "DONE $label"
}
run 135M sft_low us-west-2 sft_low_t1
run 135M raw     us-west-2 raw_t1
log "ALL DONE (instance A temp-1, 135M arms). log: $LOG"
