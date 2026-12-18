#!/usr/bin/env bash
# Judge + report for results_paper_protocol/ once raw's Instruction:/Answer: generations exist.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/home/ansh/miniforge3/bin/python3
ALPACA_PY=/home/ansh/Documents/pretrain_from_scratch/.venv-alpaca/bin/python
L=/home/ansh/Documents/pretrain_from_scratch/logs
while pgrep -f "out-dir results_paper_protocol" >/dev/null; do sleep 30; done
grep -q "wrote results_paper_protocol/generations_alpacaeval.json" $L/exp03b_generate_raw_instruction.log
pkill -f "nvidia-smi --query-gpu=timestamp,power.draw" || true
OPENAI_API_KEY=$(grep '^OPENAI_API_KEY=' /home/ansh/Documents/pretrain_from_scratch/.env | cut -d= -f2- | tr -d "'\" "); export OPENAI_API_KEY
export BENCH_DIR=/home/ansh/Documents/pretrain_from_scratch/data/benchmarks
$PY scripts/merge_paper_protocol.py
$PY src/external_judge.py --dir results_paper_protocol --judge-model gpt-5.4-mini-2026-03-17
$ALPACA_PY src/external_alpacaeval.py --dir results_paper_protocol --model sft_low --baselines raw
$PY src/report.py --dir results_paper_protocol --title "Experiment 03b: paper protocol, raw prompted with Instruction:/Answer:"
echo PIPELINE DONE
