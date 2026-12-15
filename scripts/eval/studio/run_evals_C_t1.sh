#!/usr/bin/env bash
# TEMP-1 re-run, Instance C — 1.7B arms (us-east-2). Generative at temp 1; MC SKIPPED; triviaqa
# capped 1000 (as in the temp-0 1.7B run). *_t1 labels.
# Launch:  nohup bash ~/run_evals_C_t1.sh > ~/run_evals_C_t1.out 2>&1 & disown
set -uo pipefail
cd ~/eval_out
LOG=~/evals_C_t1_$(date +%Y%m%d_%H%M%S).log
GPUS=0,1,2,3,4,5,6,7
log(){ echo "===== $(date -u) $* =====" | tee -a "$LOG"; }
run(){
  local model="$1" arm="$2" region="$3" label="$4"
  log "START $label (model=$model arm=$arm region=$region)  [TEMP 1, skip-mc, triviaqa 1000]"
  for attempt in 1 2 3; do
    echo "--- $label attempt $attempt ---" | tee -a "$LOG"
    AWS_DEFAULT_REGION="$region" python run_all_evals.py \
      --model "$model" --arm "$arm" --run-label "$label" \
      --full-sweep --sweep-stride 2 --decodes greedy --cleanup-checkpoints \
      --gen-temp 1.0 --skip-mc --triviaqa-limit 1000 \
      --gpus "$GPUS" >> "$LOG" 2>&1 && break
    echo "--- $label attempt $attempt failed; retry in 120s ---" | tee -a "$LOG"; sleep 120
  done
  log "DONE $label"
}
run 1.7B sft_low us-east-2 sft_low_1p7b_t1
run 1.7B raw     us-east-2 raw_1p7b_t1
log "ALL DONE (instance C temp-1, 1.7B arms). log: $LOG"
