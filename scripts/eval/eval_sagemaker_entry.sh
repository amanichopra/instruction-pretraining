#!/bin/bash
# SageMaker entrypoint for the Part B batch eval. Installs lm-eval-harness (not in the
# training image), routes caches to /tmp, then runs eval_entry.py. Channels are mounted
# under /opt/ml/input/data/{ckpt_raw,ckpt_sft_low,val}; outputs go to /opt/ml/output/data.
set -e
export HF_HOME="/tmp/hf_cache"
export HF_DATASETS_CACHE="/tmp/hf_cache/datasets"
export TMPDIR="/tmp/hf_cache"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_DATASETS_CACHE"

echo "Installing lm-eval-harness..."
pip install --quiet "lm-eval==0.4.9" || pip install --quiet lm-eval

echo "GPU check:"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
df -h /tmp /opt/ml || true

echo "Launching eval_entry.py (config via env vars)"
python /opt/ml/code/eval_entry.py
