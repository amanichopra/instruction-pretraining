#!/usr/bin/env bash
# Instance A — the instance that HAS the existing ~/eval_out data.
# Runs the 4 data-backed arms sequentially, generative-only (MC preserved / resumed).
#   135M sft_low, 135M raw  (us-west-2) — purge generative, keep MC, re-run with new stops/defs
#   1.7B sft_low, 1.7B raw  (us-east-2) — re-run generative (per-artifact resume skips MC + done gen)
# Run on Instance A AFTER: docker healthy (restart instance if exit-125), run_all_evals.py +
# probes_suite.py + instruction_suite.jsonl copied next to this script, in ~/eval_out.
# Launch:  nohup ~/run_evals_A.sh > ~/run_evals_A.out 2>&1 & disown
set -uo pipefail
cd ~/eval_out
LOG=~/evals_A_$(date +%Y%m%d_%H%M%S).log
GPUS=0,1,2,3,4,5,6,7
log(){ echo "===== $(date -u) $* =====" | tee -a "$LOG"; }

# Delete ONLY generative artifacts in a given eval_out arm dir; KEEP lm_eval_completion (MC).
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

# run <model> <arm> <region> <run_label> [purge]
run(){
  local model="$1" arm="$2" region="$3" label="$4" do_purge="${5:-}"
  [ "$do_purge" = "purge" ] && purge_gen "$label"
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

# 135M (us-west-2): purge generative (keep MC), re-run. run-label = arm (writes back to eval_out/<arm>).
run 135M sft_low us-west-2 sft_low      purge
run 135M raw     us-west-2 raw          purge
# 1.7B (us-east-2): re-run generative; per-artifact resume keeps MC + already-done gen ckpts.
# NOTE: these were computed with OLD stops; delete their generative _done markers so the new
# stop/max_tokens defs actually recompute (otherwise resume skips them as "done").
purge_gen sft_low_1p7b
run 1.7B sft_low us-east-2 sft_low_1p7b
purge_gen raw_1p7b
run 1.7B raw     us-east-2 raw_1p7b

log "ALL DONE (instance A). log: $LOG"
