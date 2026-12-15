#!/usr/bin/env bash
# Instance B — the FRESH/EMPTY instance (no prior ~/eval_out data).
# Runs both 360M arms sequentially as FULL fresh sweeps (MC + generative) — no prior eval exists
# for 360M, so nothing to preserve/resume. us-east-2.
#   360M sft_low (final ckpt 46735), 360M raw (final 95835; checkpoints consolidated into one prefix)
# Run on Instance B AFTER: docker healthy, run_all_evals.py + probes_suite.py +
# instruction_suite.jsonl copied next to this script, in ~/eval_out.
# Launch:  nohup ~/run_evals_B.sh > ~/run_evals_B.out 2>&1 & disown
set -uo pipefail
cd ~/eval_out
LOG=~/evals_B_$(date +%Y%m%d_%H%M%S).log
GPUS=0,1,2,3,4,5,6,7
log(){ echo "===== $(date -u) $* =====" | tee -a "$LOG"; }

# run <model> <arm> <region> <run_label>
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

# 360M (us-east-2): full fresh sweeps. --model 360M resolves prefixes/final-steps; --run-label
# keeps them in dedicated eval_out dirs (the guard would also auto-suffix, but be explicit).
run 360M sft_low us-east-2 sft_low_360m
run 360M raw     us-east-2 raw_360m

log "ALL DONE (instance B). log: $LOG"
