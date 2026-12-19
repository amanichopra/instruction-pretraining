# Learning trajectories: raw-document vs instruction-format pretraining

Does pretraining on instruction-formatted data change **what order** or **when** a model learns
skills? This experiment tests the Implicit Curriculum Hypothesis of Liu et al. 2026, "What Do
Language Models Learn and When?" ([arXiv:2604.08510](https://arxiv.org/abs/2604.08510)), across
training-data formats.

It re-trains the three arms of [experiment 01](../01_fineinstructions_replication/) with dense
checkpoints and benchmarks every checkpoint:

| arm | training data |
|---|---|
| **A** `arm_a_pretrain` | raw Nemotron-CC documents, 1B tokens |
| **B** `arm_b_sft_from_scratch` | instruction/answer pairs from the same document pool, 1B tokens |
| **C** `arm_c_pretrain_then_sft` | arm A's final checkpoint + 50M tokens of SFT |

**Status:** complete (training and evals finished 2026-12-05; analysis 2026-12-07).

## Runs

| model | seeds | snapshots per arm | evaluated checkpoints |
|---|---|---|---|
| 135M (SmolLM2-135M shape, random init) | 0, 1 | A/B 40 (step 0 → 7,629), C 12 (step 0 → 381) | 184 |
| ~481M (preset `480m` in `src/model.py`) | 0 | same | 92 |

Training setup is identical to experiment 01 (131,072 tokens/step, AdamW, warmup + cosine) except:
- 1B tokens is about 0.6 of an epoch, so there are no epoch boundaries. Snapshots are log-spaced
  early (steps 0, 25, 50, 100, …, 1000), then every 250 steps (~33M tokens).
- At 480M the peak LR is scaled by 1/width: 7.5e-4 for A/B, 1e-4 for the C stage. The micro-batch
  is picked by a short memory probe; tokens/step is unchanged.
- Seed 1 at 135M gives a noise floor for cross-arm comparisons.

Each snapshot is scored on:
- the paper's 93-task elemental and compositional suite (exact match and teacher-forced target
  log-prob), in two prompt formats: `icl` (the paper's prompts) and `inst` (the same prompts in
  arm B's instruction template);
- nine zero-shot multiple-choice benchmarks;
- held-out cross-entropy on both data formats.

## Findings

Full write-up with figures: [`results/curriculum/REPORT.md`](results/curriculum/REPORT.md).

1. **Tasks are learned in nearly the same order in both formats.** With the paper's prompts, the
   rank correlation of emergence order between A and B is ρ = 0.93; between two seeds of one arm it
   is 0.94. The gap (0.011, 95% CI [0.000, 0.027]) is the size of seed noise. The order also
   carries over from 135M to 480M (ρ = 0.97 for A).
2. **B learns tasks later, never earlier.** B is later than A on 41–59% of tasks and earlier on
   2–7%, by about 1.1–1.3× tokens. No task is learned earlier by B in both seeds. By area under the
   curve, B is below A in 12 of 13 task families in both seeds (verbal comprehension is the
   exception).
3. **The paper's 50%-exact-match emergence point is not measurable at this scale.** Mean exact
   match on clean tasks at 1B tokens is 3–6%. Four of the ~7 tasks that reach 50% have a constant
   answer ("g" or "s").
4. **B and SFT get worse at short answers in their own instruction format.** This is answer-format
   drift (long prose answers), not lost knowledge.
5. **Few benchmarks truly decline over training** once seed noise is accounted for. BoolQ is the
   clear case, and it tracks a "yes" answer bias, not skill.
6. **At 1B tokens, 480M is no better than 135M** (val CE 2.670 vs 2.678). At ~2 tokens/param it is
   far from compute-optimal, so it is a replication at a second width, not evidence about scale.

Suggested framing: *data format changes when skills are learned, not in what order.*

## Running it

Setup and the tokenized data are the same as experiment 01 (see its README, "Setup" and "Running
it"); `data/tokens/*.bin` must exist. Then build the task suite from the authors' repo, used as data
only (none of its code is run):

```bash
git clone https://github.com/KaiserWhoLearns/ElementalTask data/elemental_src/ElementalTask
python3 -m src.data.prepare_elemental          # -> data/elemental/tasks.jsonl
```

Train and evaluate everything (135M seed 0 → 480M seed 0 → 135M seed 1). Every stage resumes, so
after a crash just relaunch the same command:

```bash
bash scripts/curriculum_all.sh >> logs/curriculum_all.log 2>&1
```

Or run parts on their own: `SEEDS=0 bash scripts/run_curriculum.sh` (135M),
`bash scripts/run_curriculum_large.sh` (480M), `scripts/eval_curriculum.sh` (evals only). Set `PY`
to choose the Python interpreter.

Timing on 1× RTX 3090: a 135M A or B arm takes ~7.5 h, C ~20 min, and the 92 snapshot evals 5–7 h.

Analysis:

```bash
python3 -m src.analysis.curriculum                      # -> results/curriculum/analysis.json, figs/
python3 -m src.analysis.curriculum --root results/curriculum_480m
python3 -m src.analysis.curriculum_extra                # -> results/curriculum/extra.json, figs/x_*
```

## Layout

```
src/train.py                       trainer (adds --export-steps for snapshots)
src/model.py                       model presets (adds 480m)
src/data/prepare_elemental.py      builds the 93-task suite
src/evaluation/trajectory_eval.py  scores one snapshot
src/analysis/                      curriculum.py, curriculum_extra.py
scripts/                           run_curriculum*.sh, eval_curriculum.sh, curriculum_all.sh
runs_curriculum*/s<seed>/<arm>/    config.json + metrics.jsonl (checkpoints not committed)
results/curriculum*/s<seed>/<arm>/ step_XXXXX.json (aggregates) + .items.jsonl.gz (per item)
(The per-item `.items.jsonl.gz` files, ~124 MB, are not committed; rerun `src/evaluation/trajectory_eval.py` to regenerate them. `analysis.json` and the `step_*.json` aggregates hold every reported number.)
results/curriculum/REPORT.md       the write-up
```

The rest of `src/` and `scripts/` is carried over from experiment 01 so this directory is
self-contained. Data, snapshots and checkpoints are not committed.
