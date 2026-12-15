#!/usr/bin/env bash
# Instance C (NEW/empty) — the two 1.7B arms, sequentially. Both FULL fresh sweeps (C has no prior
# data). us-east-2. These were not started anywhere, so no collision as long as instance A is cut to
# 135M-raw-only (run_evals_A_final.sh).
#   1.7B sft_low (final 93470), 1.7B raw (final 95835)
# SETUP on C first: docker healthy (docker run --rm hello-world); ECR login; pip install
#   lm-eval requests boto3 langdetect immutabledict nltk>=3.9.1 + nltk punkt/punkt_tab;
#   copy run_all_evals.py, common_local.py, probes_suite.py, instruction_suite.jsonl + this script
#   into ~/eval_out.
# Launch:  nohup bash ~/run_evals_C.sh > ~/run_evals_C.out 2>&1 & disown
set -uo pipefail
cd ~/eval_out
LOG=~/evals_C_$(date +%Y%m%d_%H%M%S).log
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
      --triviaqa-limit 1000 \
      --gpus "$GPUS" >> "$LOG" 2>&1 && break
    echo "--- $label attempt $attempt failed; retry in 120s ---" | tee -a "$LOG"; sleep 120
  done
  log "DONE $label"
}

run 1.7B sft_low us-east-2 sft_low_1p7b
run 1.7B raw     us-east-2 raw_1p7b

log "ALL DONE (instance C - both 1.7B arms). log: $LOG"
