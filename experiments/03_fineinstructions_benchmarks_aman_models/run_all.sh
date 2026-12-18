#!/usr/bin/env bash
# FineInstructions-paper benchmarks (MixEval, MT-Bench-101, AlpacaEval 2.0) on Aman's 135M
# raw and sft_low models. Every stage is resumable.
#
#   MODELS_DIR=/path/with/raw_135m,sft_low_135m  BENCH_DIR=/path/to/data/benchmarks \
#   OPENAI_API_KEY=... ALPACA_PY=/path/to/.venv-alpaca/bin/python  bash run_all.sh
#
# BENCH_DIR layout (see experiments/01_fineinstructions_replication/scripts/run_external_evals.sh
# for the download commands): alpaca_eval/alpaca_eval.json, mtbench101/mtbench101.jsonl,
# mixeval-2024-08-11/.
set -euo pipefail
cd "$(dirname "$0")"
: "${MODELS_DIR:?}" "${BENCH_DIR:?}"
PY=${PY:-python3}
ALPACA_PY=${ALPACA_PY:-python3}
export BENCH_DIR TOKENIZERS_PARALLELISM=false
# the judges read OPENAI_API_KEY from the environment or ./.env
if [ -z "${OPENAI_API_KEY:-}" ] && [ -f "${ENV_FILE:-.env}" ]; then
  OPENAI_API_KEY=$(grep '^OPENAI_API_KEY=' "${ENV_FILE:-.env}" | cut -d= -f2- | tr -d "'\" "); export OPENAI_API_KEY
fi

echo "######## generation: greedy, ChatML template for both arms ########"
# batch 16, not 64 (a 64-batch run tripped a fuse). Still peaks near the GPU's limit on the longest
# prompts: cap it first with  sudo nvidia-smi -pl 250
$PY src/external_generate.py --template chatml --context-len 2048 --batch-size "${BATCH:-16}" \
  --models raw="$MODELS_DIR/raw_135m" sft_low="$MODELS_DIR/sft_low_135m"

echo "######## MixEval + MT-Bench-101 (judge: ${JUDGE_MODEL:-gpt-5.4-mini-2026-03-17}, Batch API) ########"
$PY src/external_judge.py --judge-model "${JUDGE_MODEL:-gpt-5.4-mini-2026-03-17}"

echo "######## AlpacaEval 2.0: sft_low vs raw (gpt-4o-2024-11-20 judge) ########"
$ALPACA_PY src/external_alpacaeval.py --model sft_low --baselines raw

echo "######## report: results/REPORT.md, results/summary.json ########"
$PY src/report.py

echo "ALL DONE"
