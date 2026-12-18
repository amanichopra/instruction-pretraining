#!/usr/bin/env bash
# Experiment 04: find the best 135M model, Chinchilla-scale (20 tokens/param = 2.69B loss tokens).
# Every stage is resumable: rerun after a crash and finished work is skipped. Refuses to touch
# the GPU unless its power limit is <= MAX_W (default 150).
#
#   sudo nvidia-smi -pl 150        # once per boot (resets to 350 W on reboot)
#   setsid nohup systemd-inhibit --what=sleep:idle bash scripts/exp04_all.sh >> logs/exp04/all.log 2>&1 < /dev/null &
#
# 1. pretrain from scratch, same recipe (LR 1.5e-3 cosine, 2% warmup, 131k tok/step, seq 1024, seed 0):
#      A raw docs | B Instruction:/Answer: pairs | D Instruction-PT (doc + its pairs, one window)
#      E unified mix (50% raw / 45% pairs / 5% MC task data);  C = A + 50M tokens of B's data (LR 2e-4)
#    each base is benchmarked as soon as it finishes (src/evaluation/suite.py)
# 2. post-training on every base (src/rl/maxrl.py, train splits of 8 MC tasks), each benchmarked:
#      sft | maxrl (RL, arXiv:2610.40564) | sft_maxrl (SFT then RL)    + reinforce on B
# 3. report: results/exp04/REPORT.md
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/ansh/miniforge3/bin/python3}
MAX_W=${MAX_W:-150}
TOKENS=${TOKENS:-2690000000}
R=runs_exp04; RES=results/exp04; L=logs/exp04; T=data/tokens24
mkdir -p $R $RES $L
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

guard() {
  local w; w=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1 | cut -d. -f1)
  if [ "$w" -gt "$MAX_W" ]; then
    echo "$(date) GPU power limit is ${w} W (> ${MAX_W} W). Run: sudo nvidia-smi -pl ${MAX_W}" >&2; exit 3
  fi
}
guard
pgrep -f "nvidia-smi --query-gpu=timestamp,power.draw" >/dev/null || \
  (setsid nvidia-smi --query-gpu=timestamp,power.draw,power.limit,utilization.gpu,temperature.gpu --format=csv -l 10 >> $L/gpu_power.csv &)

declare -A BASE=( [A]=$R/base_A_raw/hf [B]=$R/base_B_inst/hf [C]=$R/base_C_raw_sft/hf
                  [D]=$R/base_D_ipt/hf [E]=$R/base_E_mix/hf )
declare -A FMT=( [A]=plain [B]=instruction [C]=instruction [D]=instruction [E]=instruction )

evalm() {  # label hf_dir
  [ -f "$RES/$1.json.done" ] && return
  guard; echo "######## eval $1 $(date)"
  $PY src/evaluation/suite.py --model "$2" --label "$1" --out "$RES/$1.json" 2>&1 | grep -v -i "warn" | tee -a $L/eval.log
  touch "$RES/$1.json.done"
}
post() {  # base mode [init_dir] [name]
  local b=$1 m=$2 init=${3:-${BASE[$1]}} name=${4:-$1_$2}
  if [ ! -f "$R/$name/hf/model.safetensors" ]; then
    guard; echo "######## post-train $name ($m from $init, fmt ${FMT[$b]}) $(date)"
    rm -rf "$R/$name"
    $PY src/rl/maxrl.py --init "$init" --out "$R/$name" --fmt "${FMT[$b]}" --mode "$m" \
      --updates "${UPDATES:-1000}" --max-watts "$MAX_W" 2>&1 | grep -v -i "warn" | tee -a $L/post_$name.log
  fi
  evalm "$name" "$R/$name/hf"
}
pretrain() {  # name tokens extra-args...   (tokens = loss-bearing tokens)
  local name=$1 toks=$2; shift 2
  [ -f "$R/$name/hf/model.safetensors" ] && return
  guard; echo "######## pretrain $name, $toks window tokens $(date)"
  $PY src/train.py --run-name "$name" --out-dir $R --model-id HuggingFaceTB/SmolLM2-135M --size 135m \
    --seq-len 1024 --micro-batch 16 --tokens-per-step 131072 --train-tokens "$toks" --min-lr-frac 0.1 \
    --seed 0 --resume --eval-every 500 --eval-batches 25 --save-every 250 --log-every 20 \
    --val-bins pretrain_val=data/tokens/pretrain.val.bin sft_val=data/tokens/sft.val.bin "$@" \
    2>&1 | tr '\r' '\n' | grep -v -i warn >> $L/pretrain_$name.log
  [ -f "$R/$name/hf/model.safetensors" ] || { echo "pretrain $name failed, see $L/pretrain_$name.log" >&2; exit 4; }
}
# masked streams (D, E) contain padding: scale window tokens so loss-bearing tokens = TOKENS
win_tokens() { $PY -c "import json;m=json.load(open('$1.meta.json'));print(int($TOKENS*m['total_tokens']/m['stats']['real_tokens']))"; }

echo "================ exp04 start $(date)"
need() { until [ -f "$1.meta.json" ]; do echo "waiting for $1 (scripts/exp04_data.sh) $(date)"; sleep 120; done; }

# ---- 1. pretraining (Chinchilla), each base benchmarked right after
need $T/pretrain.train
pretrain base_A_raw  "$TOKENS" --train-bin $T/pretrain.train.bin --lr 1.5e-3 --warmup-frac 0.02
evalm A "${BASE[A]}"
need $T/sft.train
pretrain base_B_inst "$TOKENS" --train-bin $T/sft.train.bin --lr 1.5e-3 --warmup-frac 0.02
evalm B "${BASE[B]}"
pretrain base_C_raw_sft 50000000 --train-bin $T/sft.train.bin --init-from $R/base_A_raw/ckpt --lr 2e-4 --warmup-frac 0.03
evalm C "${BASE[C]}"
need $T/ipt.train
pretrain base_D_ipt "$(win_tokens $T/ipt.train)" --train-bin $T/ipt.train.bin --train-mask $T/ipt.train.mask \
  --loss-on-completion-only --lr 1.5e-3 --warmup-frac 0.02
evalm D "${BASE[D]}"
need $T/mix.train
pretrain base_E_mix "$(win_tokens $T/mix.train)" --train-bin $T/mix.train.bin --train-mask $T/mix.train.mask \
  --loss-on-completion-only --lr 1.5e-3 --warmup-frac 0.02
evalm E "${BASE[E]}"
# 1B-token references from the earlier study (eval only)
evalm A1B runs/arm_a_pretrain/hf; evalm B1B runs/arm_b_sft_from_scratch/hf; evalm C1B runs/arm_c_pretrain_then_sft/hf

# ---- 2. post-training (SFT, RL, SFT->RL) on every base
for b in A B C D E; do
  post $b sft
  post $b maxrl
  post $b maxrl "$R/${b}_sft/hf" "${b}_sft_maxrl"
done
post B reinforce

# ---- 3. report
$PY src/analysis/exp04_report.py
echo "================ exp04 ALL DONE $(date)"
