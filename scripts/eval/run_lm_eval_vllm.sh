#!/usr/bin/env bash
# Run lm-eval-harness against the SmolLM2-135M checkpoints by serving each with vLLM
# locally (OpenAI-compatible server) and pointing lm-eval at it via `local-completions`.
#
# WHY THIS AND NOT `--model hf`: the training image ships transformers 5.19, which removed
# AutoModelForVision2Seq; lm-eval's hf backend hard-imports it and crashes on load. The
# vLLM path never imports that class — lm-eval just sends HTTP requests to the server.
#
# Run this in a SageMaker Studio terminal (or notebook cell with `!`) on a GPU instance
# (ml.g5.2xlarge / ml.g6.2xlarge / p5en — 1 GPU is plenty for 135M).
#
# Usage:
#   ./run_lm_eval_vllm.sh <checkpoint_dir> <arm_name> [task1,task2,...]
# Example:
#   ./run_lm_eval_vllm.sh /home/sagemaker-user/ckpts/raw-10276 raw
set -euo pipefail

CKPT="${1:?usage: run_lm_eval_vllm.sh <checkpoint_dir> <arm_name> [tasks]}"
ARM="${2:?provide an arm name, e.g. raw or sft_low}"
TASKS="${3:-lambada_openai,hellaswag,arc_easy,arc_challenge,piqa,winogrande,openbookqa,boolq,sciq}"

PORT=8000
SERVED_NAME="smollm2-${ARM}"
OUT_DIR="lm_eval_results/${ARM}"
export HF_HOME="${HF_HOME:-/tmp/hf_cache}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT_DIR"

echo ">> Installing vllm + lm-eval (skip if already present)..."
pip install --quiet "vllm>=0.6" "lm-eval>=0.4.5" 2>&1 | tail -1 || true

echo ">> Starting vLLM OpenAI-compatible server for: $CKPT"
# --served-model-name fixes the name lm-eval must pass as `model=`.
# --max-model-len 2048 matches training context; dtype bf16 matches the weights.
python -m vllm.entrypoints.openai.api_server \
  --model "$CKPT" \
  --served-model-name "$SERVED_NAME" \
  --dtype bfloat16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.9 \
  --port "$PORT" > "vllm_${ARM}.log" 2>&1 &
VLLM_PID=$!
trap 'echo ">> stopping vLLM ($VLLM_PID)"; kill $VLLM_PID 2>/dev/null || true' EXIT

echo ">> Waiting for vLLM to come up (tail vllm_${ARM}.log if this hangs)..."
for i in $(seq 1 120); do
  if curl -sf "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; then
    echo ">> vLLM is up."
    break
  fi
  sleep 5
  [ "$i" = "120" ] && { echo "!! vLLM did not start in 10 min"; tail -40 "vllm_${ARM}.log"; exit 1; }
done

echo ">> Running lm-eval (${TASKS}) against the local server..."
# local-completions = OpenAI /v1/completions API (log-likelihood multiple-choice tasks).
# num_concurrent parallelizes requests; tokenized_requests=False lets the server tokenize.
lm_eval --model local-completions \
  --model_args "model=${SERVED_NAME},base_url=http://localhost:8081/v1/completions,num_concurrent=16,max_retries=3,tokenized_requests=False,tokenizer_backend=huggingface,tokenizer=${CKPT}" \
  --tasks hellaswag,arc_easy,arc_challenge,piqa,winogrande,openbookqa,boolq,sciq \
  --batch_size 16 \
  --output_path "$OUT_DIR" \
  --log_samples

echo ">> Done. Results in ${OUT_DIR}/ (results_*.json). vLLM log: vllm_${ARM}.log"
