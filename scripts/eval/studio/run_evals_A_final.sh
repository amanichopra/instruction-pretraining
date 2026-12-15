#!/usr/bin/env bash
# Instance A — FINISH 135M raw ONLY. (1.7B arms moved to instance C; 360M raw on instance B.)
# A already has 135M raw ~75% done under the original driver; this trimmed driver resumes it
# (per-artifact resume skips completed checkpoints) and STOPS after — so A does NOT continue to
# 1.7B sft_low (which would collide with instance C).
# Swap in AFTER killing the original run_evals_A.sh (do it before A finishes 135M raw & auto-starts
# 1.7B sft_low). 135M sft_low is already DONE.
# Launch:  nohup bash ~/run_evals_A_final.sh > ~/run_evals_A_final.out 2>&1 & disown
set -uo pipefail
cd ~/eval_out
LOG=~/evals_A_final_$(date +%Y%m%d_%H%M%S).log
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

# 135M raw already in progress; DON'T purge (would throw away the ~75% already done). Just resume.
run 135M raw us-west-2 raw

log "ALL DONE (instance A - 135M raw only). log: $LOG"
