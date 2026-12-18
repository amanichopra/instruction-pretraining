# Experiment 03: the FineInstructions benchmarks on Aman's models

Runs the evaluation from the FineInstructions paper (Patel, Raffel & Callison-Burch,
[arXiv:2601.22146](https://arxiv.org/abs/2601.22146), Table 1) on Aman's two 135M models, so
they can be compared with the paper and with our single-GPU replication (experiment 01) on the
same benchmarks:

| model | training data | trained by |
|---|---|---|
| `raw_135m` | raw source documents | Aman, SageMaker (16× H200) |
| `sft_low_135m` | the same sources as ChatML instruction/answer pairs (lower length bracket) | Aman, SageMaker (16× H200) |

Both are SmolLM2-135M trained from random initialization with the same recipe (LR 6e-4, seed 42,
one epoch, 2,048 context); only the data format differs.

## Protocol

As in experiment 01 and the paper:

* **MixEval 2024-08-11** (Standard + Hard, 4,995 prompts) and **MT-Bench-101** single-turn
  (3,615 judged turns), judged by an OpenAI model through the Batch API.
* **AlpacaEval 2.0** (805 prompts): `sft_low` against `raw` as the reference, length-controlled
  win rate, judged by `gpt-4o-2024-11-20` with the official AlpacaEval 2.0 prompt.
* Greedy decoding, at most 512 new tokens, inside a 2,048-token context.
* **Prompt templates.** The paper prompts each model in its own training format and gives models
  pretrained on raw text the standard template (§4.3: "we format the benchmark questions and
  instructions into a chat template that matches the method's training template and use the
  standard ("Instruction:" and "Answer:") template for models pre-trained on vanilla pre-training
  data"). Two runs here:
  * `results/` (the first run): **both arms in ChatML**, `sft_low`'s training format. This
    departs from the paper for `raw`, which never saw ChatML.
  * `results_paper_protocol/` (experiment 03b, the paper's protocol): `raw` prompted with
    `Instruction: {prompt}\n\nAnswer: `, `sft_low` with ChatML. `sft_low`'s answers and judge
    verdicts are the same as in `results/` (`scripts/merge_paper_protocol.py`).

  Experiment 01 already matches the paper: its instruction arm was trained on
  `Instruction:` / `Answer:`, so both of its arms get that template.

**Judge change.** The paper and experiment 01 judged MixEval and MT-Bench-101 with
`gpt-5-mini-2025-08-07`. OpenAI has since retired it (the API returns "model has been
deprecated"), so this experiment uses **`gpt-5.4-mini-2026-03-17`**, and experiment 01's saved
generations were re-judged with the same model (`results/external_rejudge_gpt54mini/` in the
replication repo). Comparisons between the two experiments use that re-judge.

## Running it

```bash
MODELS_DIR=/path/with/raw_135m,sft_low_135m BENCH_DIR=/path/to/data/benchmarks \
ALPACA_PY=/path/to/.venv-alpaca/bin/python ENV_FILE=/path/to/.env \
  bash run_all.sh
```

`run_all.sh` runs generation (`src/external_generate.py`), the judges (`src/external_judge.py`,
`src/external_alpacaeval.py`) and the report (`src/report.py` → `results/REPORT.md` and
`results/summary.json`). Every stage is resumable: generations are saved per model and judge
verdicts are cached in `results/judge_cache_*.jsonl`, so a rerun costs nothing for finished work.
Set `JUDGE_MODEL` to change the MixEval / MT-Bench-101 judge.

**Power.** A batch-64 run on a 350 W RTX 3090 tripped the circuit's fuse. Generation now runs at
batch 16 (`BATCH=16`), which averaged 232 W while busy, but the card still reached 343 W at the end
of each benchmark, where the length-sorted batches hold the longest prompts. Batch size alone does
not cap the draw: set a power limit before running (`sudo nvidia-smi -pl 250`).

## Results

See [`results/REPORT.md`](results/REPORT.md); the headline numbers are below.

Judges: MixEval and MT-Bench-101 by `gpt-5.4-mini-2026-03-17`, AlpacaEval by `gpt-4o-2024-11-20`.
Differences are `sft_low − raw`, paired over items, with 95% bootstrap CIs. One training seed per arm.

| benchmark | raw | sft_low | sft_low − raw [95% CI] |
|---|---|---|---|
| MixEval Standard, accuracy % | 23.9 | **36.7** | +12.8 [+11.0, +14.4] |
| MixEval Hard, accuracy % | 15.8 | **25.7** | +9.9 [+6.9, +12.8] |
| MT-Bench-101 single-turn, 1–10 | 1.22 | **1.86** | +0.65 [+0.58, +0.73] |
| AlpacaEval 2.0, LC win rate of sft_low vs raw | — | **64.1%** | 516 wins / 285 losses (raw win rate 64.5% ± 1.5) |

`sft_low` emits EOS on 33% of MixEval prompts against 4% for `raw`, and `raw` picks option A on
65% of multiple-choice questions (`sft_low`: 40%). Its gain is largest on free-form MixEval
questions (24.7% vs 5.3%).

### Paper protocol: raw prompted with `Instruction:` / `Answer:` (experiment 03b)

The table above prompts `raw` in ChatML, a format it never trained on. The paper prompts models
pretrained on raw text with `Instruction:` / `Answer:` (§4.3), so `raw` was regenerated that way
(`results_paper_protocol/`; `sft_low` keeps its ChatML answers and verdicts). These are the numbers
to set beside the paper.

| benchmark | raw (Instruction:/Answer:) | sft_low (ChatML) | sft_low − raw [95% CI] | same, raw in ChatML |
|---|---|---|---|---|
| MixEval Standard, accuracy % | 25.5 | **36.7** | +11.2 [+9.4, +12.8] | +12.8 |
| MixEval Hard, accuracy % | 16.7 | **25.7** | +9.0 [+6.0, +11.9] | +9.9 |
| MT-Bench-101 single-turn, 1–10 | 1.60 | **1.86** | +0.26 [+0.18, +0.34] | +0.65 |
| AlpacaEval 2.0, LC win rate of sft_low vs raw | — | **54.1%** | 437 wins / 365 losses / 2 draws (raw win rate 55.0% ± 1.6) | 64.1% |

With its proper prompt `raw` scores higher: MixEval free-form 14.1% (ChatML: 5.3%) and MT-Bench
1.60 (1.22), though its multiple-choice accuracy falls (36.9% vs 42.6%; it picks A 70% of the time).
It still almost never stops: EOS on 0.2% of MixEval prompts (sft_low 33%), every answer runs to the
512-token cap, often repeating a list. The instruction format still wins all four benchmarks, by
less on MT-Bench-101 and AlpacaEval. Judge cost for the raw re-judge: about $6.

### Against the paper and experiment 01

Same benchmarks; both 135M studies use the same judges, so compare gains across rows rather than
absolute scores (the paper's GPT-5 mini judge is retired).

| study | MixEval Std raw → FI | MixEval Hard | MT-Bench-101 | AlpacaEval FI win rate |
|---|---|---|---|---|
| Paper, Nemotron-CC, 1.8B, 300B tokens | 24.0 → 33.0 (+9.0) | 17.1 → 21.8 | 3.5 → 3.9 | 63.6% |
| Paper, IPT corpus, 1.8B, 23B tokens | 17.8 → 31.7 (+13.9) | 14.0 → 19.2 | 1.9 → 2.8 | 73.6% |
| Experiment 01 (ours), 135M, 1B tokens, re-judged | 20.1 → 29.7 (+9.6) | 14.7 → 19.1 | 1.18 → 1.40 | 59.1% |
| **Experiment 03 (Aman), 135M** | **23.9 → 36.7 (+12.8)** | **15.8 → 25.7** | **1.22 → 1.86** | **64.1%** |

The paper's claim reproduces in both 135M builds, with MixEval and AlpacaEval gains about as large
as the paper's. The judge matters for absolute numbers: under the retired GPT-5 mini, experiment
01's B − A gap on MixEval Standard was +2.9; re-judged by gpt-5.4-mini it is +9.6 [+8.2, +11.1].

Compute: about 71 minutes of RTX 3090 time for all generation (both models, three benchmarks), and
about $30 of OpenAI API usage for judging this experiment plus the experiment 01 re-judge.

## Notes on committed files

- The MixEval and MT-Bench-101 generation dumps are committed as `*.json.gz`; run
  `gunzip -k results*/generations_*.json.gz` before re-running the judges.
- `scripts/chat.py`: interactive inference on the two models
  (`python scripts/chat.py -m both "your prompt"`; `--sample` for sampling).
