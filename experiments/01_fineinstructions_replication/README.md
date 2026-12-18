# Pretraining an LLM from scratch: raw-document vs instruction-format data

A single-GPU reproduction of the controlled experiment in **FineInstructions: Scaling
Synthetic Instructions to Pre-Training Scale** (Patel, Raffel & Callison-Burch,
[arXiv:2601.22146](https://arxiv.org/abs/2601.22146)), using the authors'
[`fineinstructions/fineinstructions_nemotron`](https://huggingface.co/datasets/fineinstructions/fineinstructions_nemotron)
dataset.

The paper's claim: because that dataset provides *supervised* instruction/answer pairs at
pre-training scale, you can skip the "pretrain then SFT" pipeline and train a model from
scratch **entirely on the instruction-tuning objective** — which is far more in-distribution
with how LLMs are actually used. They validate it with token-for-token controlled runs.

This repo reproduces that comparison end to end: data pipeline, from-scratch model init,
trainer, and an evaluation suite.

## The experiment

Every arm trains a **randomly initialized 135M-parameter Llama** (the SmolLM2-135M
architecture, weights re-initialized — see "From scratch" below) on an **identical token
budget**.

| arm | training data | what it tests |
|---|---|---|
| **A** `arm_a_pretrain` | raw Nemotron-CC documents (`text`) | standard pretraining |
| **B** `arm_b_sft_from_scratch` | the instruction/answer pairs derived from *the same document pool* | the paper's proposal: SFT format for all of pretraining |
| **C** `arm_c_pretrain_then_sft` | arm A's checkpoint + a short SFT stage | the classic pipeline, as a reference point |

### Training setup at a glance

| | arms A and B (from scratch) | arm C (SFT stage on top of A) |
|---|---|---|
| **Model** | Llama architecture (SmolLM2-135M shape), random init: **134.5M params** (106.2M non-embedding, 28.3M tied embedding). 30 layers, hidden 576, MLP 1536, GQA with 9 query / 3 KV heads, vocab 49,152 | same model, initialized from arm A's final checkpoint |
| **Tokens** | **1.0B per arm** (7,629 steps × 131,072 = 999.95M), under 1 epoch of the prepared data (1.72B raw / 1.60B SFT tokens available) | **50M** more SFT-format tokens (1.05B total including A) |
| **Training steps** | **7,629** optimizer steps | **381** optimizer steps |
| **Batch** | 131,072 tokens/step = micro-batch 16 × seq len 1024 × 8 grad-accumulation steps; documents packed into 1024-token windows | same |
| **LR schedule** | **Linear warmup then cosine decay** (no WSD, no constant phase). Warmup **2%** (152 steps) from ~0 to peak **1.5e-3**, then cosine down to **10% of peak (1.5e-4)** at step 7,629 | warmup **3%** (11 steps) to peak **2e-4**, then cosine to 2e-5 |
| **Optimizer** | **AdamW** (fused), β = (0.9, 0.95), ε = 1e-8, weight decay **0.1** on 2-D weight matrices only (none on norms/biases), grad-norm clip **1.0** | same, with fresh optimizer state |
| **Loss** | next-token cross-entropy over **all** tokens, template tokens included | same |
| **Precision / compile** | bf16 autocast, fp32 master weights, `torch.compile` | same |
| **Checkpointing** | every **500 steps** plus the final step. Each save **overwrites** `runs/<arm>/ckpt/model.pt` atomically (weights + optimizer state + step + tokens seen); at the end the model is exported to `runs/<arm>/hf` (safetensors + tokenizer) | same |
| **In-training eval** | every 500 steps: perplexity on both held-out streams (25 batches × 8 seqs × 1024 tokens each); logging every 20 steps → `runs/<arm>/metrics.jsonl` | same |
| **Seed** | 0 (bit-identical init across arms; each arm's data shuffle is seeded and reproducible, but the arms see different window orders) | 0 |
| **Hardware** | **1× NVIDIA RTX 3090 (24 GB)**, ~38.5k tok/s, ~44% MFU | same |
| **Wall time** | A: 7.2 h, B: 7.3 h | 0.4 h |

The exact launch flags are in `scripts/run_experiments.sh`, and the resolved per-run configs
(including data stats) are in `runs/<arm>/config.json`. Training curves are in
`runs/<arm>/metrics.jsonl`.

### Why the comparison is fair

The dataset stores each source document together with the synthetic instruction pairs
generated from it, so both arms can be built from exactly the same documents:

* **Same document pool.** A document enters the pool iff it has ≥1 instruction pair with a
  Flow-Judge quality score ≥ 4 (the paper's filter; keeps 56.6% of pairs). Both arms are
  built from that one pool: 2,129,188 train documents each. Arm A gets their raw text
  (1.72B tokens), and arm B gets their instruction pairs (4.6M pairs, 1.60B tokens).
* **Not document-for-document during training.** Each arm cuts its own token stream into
  1024-token windows and trains on a seeded random shuffle of them
  (`src/data/loader.py`). The 1B-token budget covers about **58%** of arm A's windows and
  about **63%** of arm B's. The two shuffles are independent because the streams have
  different lengths, so each arm trains on a different random subset of the pool, and the
  two subsets only partly overlap. Both are uniform samples of the same distribution, so this
  should not bias the comparison. It is still a matched-*pool* design, not a matched-*sample*
  one.
* **Same token budget.** Both arms train on exactly the same number of tokens, with the
  same architecture, optimizer, schedule, seed, sequence length and packing. Template
  tokens (`Instruction: ` / `\n\nAnswer: `) count against arm B's budget, as in the paper.
* **Same starting weights.** Every arm is built with `--seed 0`, so all arms begin from
  *bit-identical* random weights (`tests/test_init.py` asserts `max|delta| == 0`). What
  differs is the data format, plus which random subset of the pool each arm sees (see
  above).
* **Disjoint held-out set.** Validation comes from shard 2732, far from the training
  shards (0–11), so there is no document overlap.

### From scratch

`src/model.py` takes a real pretrained release for its architecture and tokenizer, then
re-initializes every weight. `verify_randomized()` proves no pretrained knowledge survives
by comparing our tensors against the published checkpoint:

```
n_knowledge_tensors_checked: 24
max_abs_cosine_sim_knowledge_tensors: 0.00317
is_random_init: true
```

Norm weights are excluded from that verdict on purpose — initializing them to exactly 1.0
is the correct from-scratch init, and an all-ones vector trivially correlates with any
pretrained near-ones norm vector. Only tensors that actually store learned knowledge
(embeddings, attention/MLP projections) decide the verdict.

## Status (as of 2026-11-20)

**Complete.** All three arms are trained to their full budgets (A and B: 1B tokens / 7,629
steps each; C: A's final checkpoint + 50M SFT tokens / 381 steps). They have been evaluated
with **the paper's protocol on external benchmarks**: MixEval, MT-Bench-101 and AlpacaEval,
judged by GPT-5 mini and gpt-4o for about $20 of OpenAI API usage. Final models are in
`runs/*/hf`; every number below comes from **[`results/REPORT.md`](results/REPORT.md)**
(regenerate with `python3 src/report.py`).

An earlier version of this README drew its headline from held-out FineInstructions prompts.
Those come from the same synthetic distribution arm B trains on, so that comparison favoured
B by construction. Those numbers are now only a supplementary diagnostic (below).

Not yet done (optional): a second seed, and anything at larger scale (see "Deviations").

## Findings

**Headline: at an identical 1B-token budget and on benchmarks no arm trained on,
instruction-format pretraining (B) beats standard raw-document pretraining (A) on all three of
the paper's benchmarks. That is the paper's claim, reproduced at 135M params. Against the
classic pretrain → SFT pipeline (C) the result is mixed: B wins the open-ended judged
comparisons, and C wins on MixEval knowledge questions.** All absolute scores are low, since
these are 135M models that loop and rarely stop.

| benchmark (paper's Table 1) | A (raw pretrain) | B (instruction format) | C (pretrain → SFT) |
|---|---|---|---|
| MixEval Standard, accuracy % | 23.4 | 26.3 | **29.2** |
| MixEval Hard, accuracy % | 16.9 | 18.3 | **20.2** |
| MT-Bench-101 single-turn, 1–10 | 1.14 | **1.26** | 1.22 |
| AlpacaEval 2.0 LC win rate **of B** vs this arm | 59.1% | — | 55.8% |

### 1. B vs raw-document pretraining (A): B is ahead on every benchmark

| | B − A | 95% CI |
|---|---|---|
| MixEval Standard | +3.0 pts | [+1.5, +4.6] |
| MixEval Hard | +1.5 pts | [−1.5, +4.3] (n.s.) |
| MT-Bench-101 | +0.12 | [+0.08, +0.16] |
| AlpacaEval 2.0 | 59.1% LC win rate (60.1% ± 1.5 raw; 489 wins / 314 losses) | |

Paired bootstrap CIs. B's MixEval gain shows up in both halves: free-form 9.1% vs 5.2% and
multiple choice 43.6% vs 41.5%. It's not letter bias. Every arm beats the best single-letter
baseline (28.8%), and A is the *most* biased arm, picking "A" for 62% of questions.

The size of the effect shrinks once the leak is removed. On held-out FineInstructions prompts
the judge gave B a 68.7% vs 21.0% pairwise win over A. On AlpacaEval it is 59.1%.

### 2. B vs pretrain → SFT (C): mixed

| | B − C | 95% CI |
|---|---|---|
| MixEval Standard | −2.9 pts | [−4.4, −1.3] |
| MixEval Hard | −1.9 pts | [−4.7, +0.9] (n.s.) |
| MT-Bench-101 | +0.05 | [+0.01, +0.08] |
| AlpacaEval 2.0 | 55.8% LC win rate for B (58.0% ± 1.6 raw; 461 wins / 341 losses) | |

C's MixEval lead comes from multiple choice (50.9% vs 43.6%). On free-form questions B is
slightly ahead (9.1% vs 7.5%). B wins the open-ended AlpacaEval comparison. B's MT-Bench-101
edge is only on the official worst-turn score: on the unweighted per-turn mean, C is
slightly higher (1.73 vs 1.68). C also saw ~5% more tokens (1B + 50M). The paper has no
pretrain → SFT arm, so this comparison goes beyond its claim.

### 3. Generation behaviour

| emits EOS before the 512-token cap | AlpacaEval | MT-Bench-101 | MixEval |
|---|---|---|---|
| A | 0.1% | 0.0% | 0.0% |
| B | **22%** | **27%** | **20%** |
| C | 10% | 7% | 7% |

A almost never ends its answer. B ends it most often, which is part of why it wins judged
comparisons. AlpacaEval's length control reduces this effect but doesn't remove it
(59.1% LC vs 60.1% raw).

### Supplementary: in-distribution diagnostics

These are *not* the paper's protocol. The paper declines perplexity and log-likelihood
multiple choice, and the generation and judge diagnostics use held-out FineInstructions
prompts, which are B's own training distribution. They are kept in REPORT.md sections 4–7:

* **Cross-format perplexity:** each arm is best on its own format. B pays +13% PPL on raw
  documents and gains −34% on instruction data, versus A.
* **Log-likelihood zero-shot benchmarks** (ARC, SciQ, PIQA, …): all arms are within ~1.5
  points, which is noise.
* **Held-out FineInstructions prompts:** claude-opus-5-5 pairwise judging gave B 68.7% vs A
  21.0%. This overstates the external result (59.1% on AlpacaEval) because of the leak.

### Caveats

* One seed per arm. CIs above cover item sampling, not training-seed variance.
* 135M params and 1B tokens, against the paper's 1.8B params and ~23–300B tokens. Every arm
  is near the floor on MT-Bench-101, where a dialogue scores its worst turn, so that
  benchmark separates the arms only weakly.
* AlpacaEval is judged by gpt-4o-2024-11-20, since the paper's GPT-4-Turbo has been retired.
  See "Deviations".
* Arm A was interrupted and resumed once (details below). The train loss didn't move across
  the resume.

## Results

The full tables, including per-benchmark MixEval scores, per-task MT-Bench-101 scores, CIs,
and the supplementary diagnostics, are in **[`results/REPORT.md`](results/REPORT.md)**.
Per-item judge verdicts and scores for the external benchmarks are in `results/external/`.
The raw generations, judge responses and AlpacaEval annotations (~150 MB) are not committed.
`scripts/run_external_evals.sh` regenerates them.

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # match your CUDA
pip install -r requirements.txt
```

## Running it

Run everything from this directory. Raw data, token files, checkpoints and logs are
git-ignored; the commands below regenerate them.

```bash
# 1. data: 12 train shards + 1 disjoint val shard (~12GB download)
python3 src/data/download.py --train-shards 12 --start 0 --val-shards 2732

# 2. build the two token-matched corpora (+ held-out splits)
SHARDS=$(ls data/raw/train-000{0,1}*.parquet | sort)
for arm in pretrain sft; do
  python3 src/data/prepare_data.py --arm $arm --shards $SHARDS \
    --out-dir data/tokens --split train --workers 6
  python3 src/data/prepare_data.py --arm $arm \
    --shards data/raw/train-02732-of-02755.parquet \
    --out-dir data/tokens --split val --workers 1
done

# 3. train all three arms sequentially (TOKENS sets the per-arm budget)
TOKENS=1000000000 bash scripts/run_experiments.sh

# 4. the paper's evaluation: MixEval, MT-Bench-101, AlpacaEval (needs OPENAI_API_KEY in .env)
python3 -m venv .venv-alpaca && .venv-alpaca/bin/pip install alpaca-eval "setuptools<81"   # once
bash scripts/run_external_evals.sh

# 5. optional: in-distribution diagnostics (perplexity, log-likelihood MC, held-out FI prompts)
bash scripts/run_evals.sh
export ANTHROPIC_API_KEY=...
python3 src/evaluation/judge.py --generations results/generations_template.json \
  --a arm_a_pretrain --b arm_b_sft_from_scratch --mode both
python3 src/report.py          # fold judge results into the report
```

A run that dies partway can be picked up where it stopped — weights, optimizer moments,
step counter and data position are all restored (`--resume` reads `runs/<name>/ckpt`,
which is written atomically so a crash mid-save can't leave a torn checkpoint):

```bash
python3 src/train.py --run-name arm_a_pretrain --train-bin data/tokens/pretrain.train.bin \
  --train-tokens 1000000000 --resume   # ...plus the same flags as the original launch
```

Mid-training checkpoints can be evaluated without stopping the run:

```bash
python3 src/export_ckpt.py --run runs/arm_a_pretrain   # -> runs/arm_a_pretrain/hf_step<N>
```

## Evaluation suite

**Headline evaluation: the paper's protocol, on external benchmarks.** No arm was trained
on any of these prompts.

| script | what it measures |
|---|---|
| `src/evaluation/external_generate.py` | greedy answers from every arm on MixEval 2024-08-11 (Standard 3,995 + Hard 1,000), MT-Bench-101 (3,615 judged turns, single-turn) and AlpacaEval (805), each prompt wrapped in `Instruction: ...\n\nAnswer: ` as in the paper. |
| `src/evaluation/external_judge.py` | MixEval and MT-Bench-101 graded by GPT-5 mini (the paper's judge) via the OpenAI Batch API, using each benchmark's official judge prompts and aggregation (vendored verbatim in `external_prompts.py`). Cached and resumable. |
| `src/evaluation/external_alpacaeval.py` | AlpacaEval 2.0 length-controlled win rate of arm B against each baseline arm, via the official `alpaca_eval` package (own venv). |

**Supplementary in-distribution diagnostics.** These are not the paper's protocol. The paper
declines perplexity and log-likelihood multiple choice, and `generate.py`/`judge.py` draw their
prompts from held-out FineInstructions pairs, which is arm B's own training distribution, so
they favour B by construction.

| script | what it measures |
|---|---|
| `src/evaluation/perplexity.py` | cross-format held-out PPL: every model × every format. The off-diagonal is the interesting part. Also reports answer-tokens-only PPL. |
| `src/evaluation/benchmarks.py` | zero-shot ARC-e/-c, SciQ, PIQA, HellaSwag, WinoGrande, OpenBookQA, BoolQ, LAMBADA by length-normalized log-likelihood — scored under **both** a raw-continuation prompt and the instruction template, since a single format would bias the comparison toward whichever arm it suits. |
| `src/evaluation/generate.py` | free-form generation on held-out instructions: token-F1 and ROUGE-L against the reference, plus reference-free signals (does it emit EOS instead of rambling? does it answer, or just continue the document with a new `Instruction:` header?). Writes side-by-side markdown. |
| `src/evaluation/judge.py` | pairwise win rate (both orientations) and 1–10 scoring of the `generate.py` outputs by claude-opus-5-5, with the FineInstructions reference answer shown to the judge. |

## Loss masking

The full hyperparameter list is under "Training setup at a glance". Arm B uses **full-sequence loss** (every token contributes), which is what makes it a true
token-for-token comparison against arm A and matches the paper counting template tokens in
its totals. `--loss-on-completion-only` runs the answer-tokens-only ablation instead; the
loss mask is built from character offsets, so the instruction/answer boundary token is
attributed exactly.

## Deviations from the paper

Honest list — this is a single-RTX-3090 reproduction, not a replication at scale:

* **Model size.** 135M params vs the paper's 1.8B.
* **Token budget.** 1B tokens per arm vs ~23B (IPT) / ~300B (Nemotron-CC). Both arms are
  well under one epoch of the prepared data, so neither repeats data.
* **Tokenizer.** SmolLM2's 49k vocab (Apache-2.0, ungated) rather than the paper's Llama-3
  tokenizer. `--model-id` swaps it; the token dtype widens to uint32 automatically above a
  64k vocab.
* **AlpacaEval judge.** The paper used GPT-4-Turbo, which OpenAI has retired (the API
  returns "model has been deprecated"). We use `gpt-4o-2024-11-20` with the official
  AlpacaEval 2.0 prompt and logprob-weighted scoring; only the model name differs from the
  official `weighted_alpaca_eval_gpt4_turbo` config. MixEval and MT-Bench-101 use the
  paper's GPT-5 mini (`gpt-5-mini-2025-08-07`).
* **Generation length.** Capped at 512 new tokens (MixEval's official close-ended cap) and
  bounded by the models' 1024-token context. Longer prompts are left-truncated so the
  `Answer:` cue survives. The paper doesn't state a cap.
* **MT-Bench-101 "single-turn".** The paper doesn't say how it flattened dialogues. Here each
  judged turn is one prompt holding the gold earlier turns plus the current message. Judging
  and aggregation are the official ones.
* **Arm C token accounting.** Arm C continues from arm A's *final* checkpoint, so it sees
  1B + 50M tokens — about 5% more than arms A and B. If arm B still wins on
  instruction-following, it wins despite that handicap.
* **Arm A was interrupted once.** The machine went down at step 5020; arm A resumed from
  its step-5000 checkpoint, which predates optimizer-state saving, so Adam moments
  restarted from zero with a 100-step LR re-warmup (`--rewarm-steps`). Train loss was
  unchanged across the resume (3.25–3.28 on both sides), and data order is preserved, so
  the effect on the comparison should be negligible. Later checkpoints include optimizer
  state.
* **Data scale.** 12 of 1,909 available shards (~2.1M of ~1.2B pairs).
* **PIQA source.** Loaded from `baber/piqa` (a parquet mirror of the canonical 1,838-row
  validation split); the original `ybisk/piqa` ships a loading script that `datasets>=5`
  no longer executes.

## Layout

```
src/model.py                  architecture from a pretrained release, weights randomized
src/train.py                  trainer (packed memmap, bf16, cosine, resumable)
src/export_ckpt.py            mid-training checkpoint -> HF dir
src/report.py                 aggregate all artifacts -> results/REPORT.md
src/data/download.py          fetch parquet shards + judge score files
src/data/prepare_data.py      judge filter, matched doc pool, tokenize, pack
src/data/loader.py            memmap windows + seeded epoch-aware shuffle
src/evaluation/external_*.py  the paper's evaluation: MixEval, MT-Bench-101, AlpacaEval
src/evaluation/alpaca_configs AlpacaEval judge config (official prompt, gpt-4o)
src/evaluation/               in-distribution diagnostics: perplexity, benchmarks, generation, judge
tests/test_loss.py            chunked loss == full-batch cross-entropy (loss and grads)
tests/test_scoring.py         vectorized benchmark scorer == naive reference loop
tests/test_init.py            arms share identical init; init carries no pretrained weights
scripts/run_experiments.sh    all three arms, sequentially
scripts/run_external_evals.sh the paper's evaluation (external benchmarks) + report
scripts/run_evals.sh          in-distribution diagnostics + report
scripts/run_all.sh            train + eval, holding a sleep inhibitor
results/REPORT.md             all result tables (generated)
results/*.json, *.md          raw eval outputs, side-by-side generations, judge verdicts
runs/<arm>/config.json        resolved hyperparameters + data stats for each run
runs/<arm>/metrics.jsonl      training loss / LR / grad-norm / eval curves
```
