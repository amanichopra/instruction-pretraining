#!/usr/bin/env bash
# Instance A — TRIMMED driver (1.7B sft_low MOVED to instance B).
# Remaining A work: 135M raw, 1.7B raw (135M sft_low handled by the original run_evals_A.sh).
# Safe to run even if the original A driver is mid/active: per-artifact resume skips completed
# checkpoints, so nothing is recomputed. Relaunch this AFTER killing the original A driver at an
# arm boundary (i.e. once 135M sft_low has finished), so A doesn't also run 1.7B sft_low.
#   135M raw   (us-west-2) — purge generative, keep MC, re-run
#   1.7B raw   (us-east-2) — purge generative _done, re-run (per-artifact resume keeps MC/done gen)
# Launch:  nohup bash ~/run_evals_A2.sh > ~/run_evals_A2.out 2>&1 & disown
set -uo pipefail
cd ~/eval_out
LOG=~/evals_A2_$(date +%Y%m%d_%H%M%S).log
GPUS=0,1,2,3,4,5,6,7
log(){ echo "===== $(date -u) $* =====" | tee -a "$LOG"; }

purge_gen(){
  local d=~/eval_out/"$1"
  [ -d "$d" ] || { log "WARN $d missing, skip purge"; return; }
  log "PURGE generative in $d (keep lm_eval_completion / MC)"
  find "$d" -maxdepth 2 -type f \( \
      -name 'toy_*.json' -o -name 'elemental_*.json' -o \
      -name 'toy_shots_*.json' -o -name 'instruct_*.json' -o -name '_icl.json' \) -delete
  find "$d" -maxdepth 2 -type d \( -name 'lm_eval_gen_*' -o -name 'lm_eval_ifeval_*' \
      -o -name 'lm_eval_mmlu_gen_*' \) -exec rm -rf {} + 2>/dev/null
  rm -f "$d"/icl_sweep.json
}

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

purge_gen raw;          run 135M raw     us-west-2 raw
purge_gen raw_1p7b;     run 1.7B raw     us-east-2 raw_1p7b

log "ALL DONE (instance A trimmed). log: $LOG"
