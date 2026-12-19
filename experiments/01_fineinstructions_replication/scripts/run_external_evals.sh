#!/usr/bin/env bash
# The paper's evaluation on external benchmarks: MixEval, MT-Bench-101 (single-turn), AlpacaEval.
# Needs OPENAI_API_KEY (env or .env) and the AlpacaEval venv (see src/evaluation/external_alpacaeval.py).
# Every stage is resumable: finished generations and cached judge verdicts are not redone.
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
B=data/benchmarks

echo "######## benchmark data ########"
python3 - <<'EOF'
from huggingface_hub import hf_hub_download
for f in ["alpaca_eval.json"]:
    hf_hub_download("tatsu-lab/alpaca_eval", f, repo_type="dataset", local_dir="data/benchmarks/alpaca_eval")
EOF
mkdir -p $B/mtbench101
[ -s $B/mtbench101/mtbench101.jsonl ] || curl -sSL -o $B/mtbench101/mtbench101.jsonl \
  https://raw.githubusercontent.com/mtbench101/mt-bench-101/main/data/subjective/mtbench101.jsonl
if [ ! -d $B/mixeval-2024-08-11 ]; then  # the paper's version; the HF copy is the older 2024-06-01
  tmp=$(mktemp -d); git clone -q --depth 1 https://github.com/Psycoy/MixEval.git "$tmp/MixEval"
  cp -r "$tmp/MixEval/mix_eval/data/mixeval-2024-08-11" $B/; rm -rf "$tmp"
fi

MODELS=()
for arm in arm_a_pretrain arm_b_sft_from_scratch arm_c_pretrain_then_sft; do
  MODELS+=("$arm=runs/$arm/hf")
done

echo "######## generation (greedy, Instruction:/Answer: template) ########"
python3 src/evaluation/external_generate.py --models "${MODELS[@]}"

echo "######## MixEval + MT-Bench-101 (GPT-5 mini, Batch API) ########"
python3 src/evaluation/external_judge.py

echo "######## AlpacaEval 2.0 (B vs each baseline) ########"
.venv-alpaca/bin/python src/evaluation/external_alpacaeval.py \
  --model arm_b_sft_from_scratch --baselines arm_a_pretrain arm_c_pretrain_then_sft

python3 src/report.py --out results/REPORT.md
echo "EXTERNAL EVALS COMPLETE -> results/REPORT.md"
