# Experiment 04: exact-scored benchmark suite (and a prepared Chinchilla-scale + RL study)

**Status:** benchmark suite complete (2026-12-17). The Chinchilla-scale retrain and RL stage are
implemented but were cancelled before training (about 50 h per model at a 150 W GPU cap, more than the
deadline allowed).

## What was run

Experiment 01's three 135M, 1B-token arms, A (raw text), B (`Instruction:/Answer:` from scratch,
"SFT pretraining") and C (A + 50M tokens of instruction CPT), on benchmarks the FineInstructions paper
does not use:

- **log-likelihood multiple choice** (lm-eval-harness style, acc_norm by bytes): WinoGrande, PIQA,
  HellaSwag, ARC-Easy/Challenge, BoolQ, SIQA, OpenBookQA, MMLU, SciQ, CommonsenseQA, 0- and 5-shot;
- **generative multiple choice**: options listed with letters, the model writes the letter (greedy);
- **BLiMP** (grammaticality minimal pairs).

Each model is prompted in its own training format, and, as a control, both models with the same
prompt (plain and instruction). CIs are paired bootstrap over items.

```bash
sudo nvidia-smi -pl 150          # the scripts refuse to run above 150 W
bash scripts/exp04_eval_existing.sh        # -> results/exp04_existing/{A,B,C}.json
python src/analysis/exp04_compare.py       # -> results/exp04_existing/REPORT.md, compare.json
```

## Findings

Full table: [results/exp04_existing/REPORT.md](results/exp04_existing/REPORT.md).

- **A near-tie overall.** Log-likelihood mean (IPT-9) 39.1 / 39.2 / 39.6 (A / B / C). B is
  significantly better on 3 of 35 rows and worse on 13.
- **B's BoolQ lead is a "yes" bias, not reading comprehension**: +11.4 at 5-shot, +2.1 at 0-shot,
  +4.9 generative, and it holds with the same prompt for both models (+12.0 plain, +13.5 instruction).
  But 62.2% of BoolQ validation answers are "yes": B and C answer "yes" to every question at 0-shot
  (scoring exactly 62.2) and 84-96% of the time at 5-shot, while A drops to 39% "yes" (48.1) at 5-shot.
  No arm beats always-"yes". SIQA generative 5-shot with the same
  instruction prompt: +5.8.
- **A (raw) wins grammar and some knowledge**: BLiMP 78.9 vs 75.7, ARC-Easy -5.2, CommonsenseQA -2.1.
- **Generative MC exposes answer format**: at 0-shot A writes a valid letter 76% of the time, B 9%
  (22.6 vs 2.0); with 5 shots they tie (30.3 vs 31.2) and the CPT arm collapses (18.1).
- MMLU is at chance for every arm.
- The same-prompt control changes the log-likelihood means and gaps by at most 2.5 points, so at 135M the
  prompt format does not drive the log-likelihood comparison.

## Prepared but not run

- `src/data/prepare_exp04.py`: two new arms, D (Instruction Pre-Training style: document followed by
  its own pairs in one window) and E (a unified raw + instruction + task mixture), at the Chinchilla
  budget of 2.69B tokens for 135M parameters.
- `scripts/exp04_all.sh`: retrain A, B, D, E at 2.69B tokens, run the suite, then post-train each with
  SFT and with reward-weighted RL.
- `src/rl/maxrl.py`: MaxRL-style reward-filtered SFT weighted by 1/p̂ (modes `maxrl`, `reinforce`,
  `sft`) on verifiable multiple-choice tasks, holding MMLU, HellaSwag, WinoGrande and GSM8K out.
- `src/train.py` adds `--init-optimizer` and `--data-offset-steps` for continuing a run
  (`scripts/run_extend.sh`, the 2B-token extension).

`src/` is a snapshot of the full training/evaluation package at the time of this experiment; data
and checkpoints are not committed.
