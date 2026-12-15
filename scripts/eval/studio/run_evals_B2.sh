#!/usr/bin/env bash
# Instance B — EXTENDED driver: its two 360M arms PLUS the moved 1.7B sft_low (rebalanced off A).
# All us-east-2, all FULL fresh sweeps (B has no prior eval data to preserve). Per-artifact resume
# skips any 360M checkpoints already completed by the original run_evals_B.sh, so relaunching this
# (after killing the original B driver at an arm boundary) resumes rather than restarts.
#   360M sft_low (final 46735), 360M raw (final 95835), 1.7B sft_low (final 93470)  [all us-east-2]
# Launch:  nohup bash ~/run_evals_B2.sh > ~/run_evals_B2.out 2>&1 & disown
set -uo pipefail
cd ~/eval_out
LOG=~/evals_B2_$(date +%Y%m%d_%H%M%S).log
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

run 360M sft_low us-east-2 sft_low_360m
run 360M raw     us-east-2 raw_360m
run 1.7B sft_low us-east-2 sft_low_1p7b   # MOVED from instance A

log "ALL DONE (instance B extended). log: $LOG"
