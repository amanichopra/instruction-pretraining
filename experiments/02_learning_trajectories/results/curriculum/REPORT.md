# Learning trajectories: raw-document vs instruction-format pretraining

Analysis of the curriculum study, generated 2026-12-07. It tests the Implicit Curriculum Hypothesis
(Liu et al. 2026, arXiv:2604.08510) across training-data formats.

**Runs analyzed**
- 135M params, seeds 0 and 1:
  - A (raw documents) and B (instruction format): 40 snapshots each, 0 → 1B tokens.
  - C (A + 50M tokens of SFT): 12 snapshots.
- 480M params, seed 0: the same three arms.

**Snapshot evals**
- The paper's 93-task elemental and compositional suite, in two prompt formats: `icl` (the paper's
  prompts) and `inst` (the same prompts in the instruction template B was trained on).
- Nine zero-shot multiple-choice benchmarks.
- Held-out cross-entropy (CE) on both data formats.

**Code**
- `src/analysis/curriculum.py`: first pass. Writes `analysis.json`.
- `src/analysis/curriculum_extra.py`: noise floors, task audit, declines, the SFT stage and scale.
  Writes `extra.json`.
- Figures: `figs/`, plus `../curriculum_480m/figs/` for the 480M run.

## TL;DR

1. **The order in which tasks are learned is almost the same for both formats.** With the paper's
   prompts, the rank correlation of task emergence order between A and B is ρ = 0.93. Between two
   seeds of the same arm it is ρ = 0.94. The gap is 0.011 (95% CI [0.000, 0.027]), the same size
   as seed noise. With instruction-template prompts the gap is larger but still small: 0.055
   [0.02, 0.11]. The ordering also carries over from 135M to 480M (ρ = 0.97 for A).
2. **B learns tasks later, never earlier.** Using the paper's prompts:
   - B reaches each task's threshold later than A on 59% (seed 0) and 41% (seed 1) of tasks, and
     earlier on only 2–7%.
   - The typical lag is small, about 1.1–1.3× more tokens.
   - The lag is task-specific and partly replicates: the per-task shifts correlate across seeds at
     Spearman r = 0.49 with the paper's prompts and 0.59 with the instruction template.
   - The format effect is about 2× seed noise (mean |shift| 0.097 vs 0.051 decades).
   - No task is learned earlier by B in both seeds.
   - The threshold-free area under the curve (AUC) puts B below A in 12 of 13 task families, in both
     seeds. The exception is verbal comprehension, where B is ahead by about +0.05.
3. **Paper-protocol emergence (50% exact match) cannot be measured at this scale.** Mean exact
   match on clean tasks at 1B tokens is 3–6%. Only about 7 tasks ever reach 50%, and 4 of those are
   artifacts of the task suite: their answer is always "g" or "s" (section 1).
4. **B and SFT get worse at short-answer elicitation in their own instruction format.**
   - B is evaluated in the instruction template it was trained on, yet its target log-prob there
     ends 1.1 nats/token below A's.
   - 50M tokens of SFT (A → C) lowers it by about 2 nats/token in nearly every family.
   - The cause is format, not lost knowledge: B answers in long prose ("The cat is a cat, and it's
     a cat…"), not "cats".
5. **Few benchmarks get worse over training once seed noise and selection are accounted for.**
   - Late drops in multiple-choice accuracy mostly do not replicate across seeds.
   - BoolQ is the clear case. It tracks an answer bias, not skill: B sits at the always-"yes"
     majority, 0.625. The 480M arm A falls from 0.56 to 0.44.
   - With the paper's prompts, the declines in target log-prob that replicate across seeds sit in
     the multiple-choice "aptitude test" items (the paper's TextFRCT tasks) and in letter-extraction
     tasks.
6. **At 1B tokens, the 480M model is not better than the 135M one.** Validation CE is 2.670 vs
   2.678 and task exact match is lower. At about 2 tokens/param it is far from compute-optimal, so
   the 480M run is a replication at a second width, not evidence about scale.

## 0. Sanity: what each arm learned

| final, seed 0 (seed 1) | A | B | C |
|---|---|---|---|
| CE on raw-document val | **2.678** (2.685) | 2.803 (2.800) | 2.707 (2.715) |
| CE on instruction-format val | 2.720 (2.729) | **2.273** (2.265) | 2.327 (2.332) |
| mean multiple-choice accuracy (len-norm) | 0.416 (0.409) | 0.409 (0.408) | 0.413 (0.411) |
| mean exact match, clean tasks, paper prompts | 0.051 (0.058) | 0.038 (0.043) | 0.043 (0.056) |

480M seed 0:
- Raw-document val CE: A 2.670, B 2.797, C 2.699.
- Instruction-format val CE: A 2.706, B 2.258, C 2.339.
- Mean multiple-choice accuracy: A 0.397, B 0.407, C 0.418.

Each arm is best on its own distribution. On the zero-shot multiple-choice suite all three arms are
about tied and close to chance.

## 1. Task-suite audit (affects how the paper's metric reads)

| issue | tasks |
|---|---|
| near-constant answer | `gerund_last`, `gerund_reverse_first` (always "g"); `plural_last`, `plural_reverse_first` (90% "s"); `ignoring_context` (1 item) |
| 2 answer classes | `logical_ops:conjunction` (true/false), `RL1_Nonsense_Syllogisms` |
| < 20 items | `basic_arithmetic`, `string_analogy` (10), `part_of_speech` (15) |

- At a 50% exact-match threshold, the first tasks to "emerge" in every run are the four constant-answer
  composites, at 66–131M tokens. That is why the composite-before-prerequisite violation rate under
  the paper's metric is 10/10 in every run: an artifact of the suite.
- Under the log-prob definition the violation rate is 40–50% (A0 46/104, B0 52/104, A1 41/104,
  B1 43/104). That is no better than chance, so at this scale there is no evidence that
  prerequisites come before composites.
- All the statistics below use the **83 clean tasks**.

## 2. Is the learning order the same? (paper's H2, across formats)

The emergence time for each task and run is defined as follows:
1. Smooth the mean target log-prob/token over snapshots (σ = 1, as in the paper).
2. Find the first crossing of a level shared by every arm and seed: halfway from the shared random
   init to the best final value any run reached.

![rho](figs/x_rho_noise_floor.png)

| 135M, clean tasks | mean ρ within format (A0–A1, B0–B1) | mean ρ across formats (4 pairs) | gap [95% task-bootstrap CI] |
|---|---|---|---|
| paper prompts | 0.943 | 0.933 | 0.011 [0.000, 0.027] |
| instruction template | 0.971 | 0.915 | 0.055 [0.020, 0.110] |

- **Across model widths**, the 135M and 480M seed-0 orderings correlate:
  - A: ρ = 0.97 (paper prompts), 0.85 (instruction template).
  - B: ρ = 0.87 and 0.83.
- **480M A vs B:** ρ = 0.96 with the paper's prompts and 0.68 with the instruction template. There
  is no second seed at 480M to compare against.

So the implicit curriculum is conserved across data formats. Raw documents and instruction-reformatted
documents teach skills in the same order. The difference with the paper's prompts is the same size as
seed noise. With instruction-template prompts there is a small but real reordering, which comes from
B's prompt-format drift (section 4).

Per-run heatmaps: `figs/emergence_heatmap_logp_icl.png` and `figs/emergence_heatmap_logp_inst.png`.

## 3. Is the timing the same? Who learns what first

![shift](figs/x_shift_replication_icl.png)

| 135M, clean tasks | B later | B earlier | mean shift (decades) | shift corr. across seeds | mean \|shift\|: format vs seed |
|---|---|---|---|---|---|
| paper prompts, s0 / s1 | 59% / 41% | 2% / 7% | +0.12 / +0.05 | 0.49 | 0.097 vs 0.051 |
| instruction template, s0 / s1 | 50% / 44% | 3% / 9% | +0.23 / +0.12 | 0.59 | 0.19 vs 0.09 |

At 480M: B later on 44% of tasks with the paper's prompts (shift +0.07) and 58% with the instruction
template (+0.33).

**B is ≥ 0.15 decades later in both seeds** on:
- **Paper prompts:** `first_letter`, `present_to_gerund`, `CV1_Scrambled_Words`, `CV2_Hidden_Words`,
  and the composites `first_upper`, `translate_eng_sp_first`, `translate_fr_eng_reverse`,
  `translate_sp_eng_reverse`.
- **Instruction template:** 23 tasks, mostly letter extraction, lowercase, English↔French/Spanish
  translation and their composites.

**B earlier in both seeds:** no task.
- Under the paper's 50% exact-match metric, B reached `logical_ops:negation` and `conjunction`
  first. But conjunction is binary, and this effect does not hold up under log-prob.

**Threshold-free view** (AUC of target log-prob over log tokens, B − A, seeds 0/1, paper prompts):
- **Every family except verbal comprehension is below 0 in both seeds.** Examples: induction
  −1.03/−0.76, arithmetic −0.38/−0.35, world knowledge −0.41/−0.26, string ops −0.33/−0.25.
- **Verbal comprehension:** +0.05/+0.04.
- **480M** has the same signs, with induction at −0.88.

Family curves: `figs/family_icl_logp_tok_s{0,1}.png`, `figs/family_icl_em_s*.png` and
`figs/family_inst_logp_tok_s*.png`.

Interpretation: per training token, B learns the same skills in the same order but slightly later.
This fits B spending part of its token budget on template and long-form answer tokens. The lag is
largest for surface-form skills (letter manipulation, translation, induction-style copying), which raw
text rewards directly.

## 4. Format drift: instruction-format training makes the instruction-format probe worse

| mean target log-prob/token, clean tasks, 1B tokens | A | B | C |
|---|---|---|---|
| paper prompts, s0 | −4.65 | −4.95 | −4.85 |
| instruction template, s0 | **−6.24** | −7.34 | −8.23 |

- **B in its own instruction template:**
  - Its target log-prob peaks around 700–800M tokens.
  - It declines significantly on 62 of 80 clean tasks in each seed, and on 54 in both seeds. For A
    the counts are 28–31 per seed and 24 in both.
- **SFT (A → C), instruction template:** about −2 nats/token in every family, with string ops at
  −3.7/−2.7.
- **SFT (A → C), paper prompts:**
  - Smaller losses, concentrated in logic (−0.9/−0.7), induction (−2.3/−1.3) and reading
    comprehension.
  - Exact match is nearly unchanged.

Generations confirm the mechanism. To "Instruction: …b ->\n\nAnswer:", A emits short continuations or
boilerplate, while B emits a long sentence. The probe expects a one-token answer, so it penalizes the
chat style these arms were trained for. This is a measurement caveat for any trajectory study that
compares formats: the probe format must be fixed, and the paper's prompts are the fairer one.

## 5. What gets worse over training

The criteria for a decline:
- The smoothed peak comes at least 3 snapshots before the end.
- The peak window is above the mean of the last 3 snapshots by a margin whose item-bootstrap 95% CI
  excludes 0.
- The drop is at least 0.10 in exact match or log-prob.
- **Replicated** means the decline is found in both seeds.

**Elemental tasks, paper prompts (135M):**
- **Exact match:** no replicated declines (2–4 per run, all seed-specific).
- **Log-prob, replicated in A:** 14 tasks.
  - Mostly TextFRCT aptitude tests: arithmetic aptitude RG1–3, inference RL3, deciphering RL4,
    letter sets I1, locations I2, incomplete words CV3.
  - Also last-letter, French/Spanish→English translation, and `*_first` composites.
- **Log-prob, replicated in B:** 12 tasks, mostly the vocabulary tests V1–V5, plus the same
  letter-extraction tasks.
- These tasks have a small set of answer options (letters or digits). The declines fit the model
  settling into a preference for one option, not losing a skill. Exact match on them is near 0
  throughout.

**Multiple-choice benchmarks (len-norm accuracy):**
- **ARC-Challenge** peaks at 3–20M tokens at about 0.27 and then settles near chance, around 0.24.
  This happens in every run and is distractor-bias noise around 0.25. At 480M, B's raw-prompt score
  falls to 0.213, below chance (CI excludes 0).
- **BoolQ:** B locks onto "yes" (0.625 = majority) from about 200M tokens onward. A drifts.
  - 135M s1, instruction template: 0.58 → 0.52.
  - 480M: 0.56 → 0.44 in both prompt formats, a significant drop below majority.
- **No other benchmark** has a decline that replicates across seeds.
- **Stable gaps between arms:**
  - A beats B on SciQ (+0.04–0.06, both seeds and both widths) and on ARC-Easy (+0.01–0.05).
  - B beats A on LAMBADA (+0.01–0.02).
  - The rest are ties within noise.

![mc](figs/x_mc_raw_both_scales.png)

## 6. Caveats

- **Exact match is near 0 at this scale**, so the headline timing and ordering results rest on
  target log-prob. The paper's 50% exact-match definition only yields 4–10 tasks per run, mostly
  degenerate ones.
- **Snapshot spacing** is about 16M tokens early and 33M late. One snapshot at 100M tokens is about
  0.06 decades, so shifts below about 0.05 decades are within grid resolution.
- **There is one seed at 480M.** Its within-format noise floor is borrowed from 135M.
- **Item-bootstrap CIs ignore seed variance.** Only claims that replicate across seeds are treated
  as findings.
- **The halfway level depends on the final values.** When one arm ends far below the other (B in
  the instruction template), the level is set by A, which makes B's lag look larger.

## Suggested paper framing

"Data format changes *when*, not *what order*." Instruction-reformatted pretraining keeps the implicit
curriculum: ρ is the same as between seeds with neutral prompts. It delays acquisition modestly and
consistently, by about 1.1–1.3× tokens per task. B is never faster on any task in both seeds. The
apparent reorderings and "declines" are mostly probe-format effects. We show this with a
format-controlled probe.

Possible follow-ups:
1. A second 480M seed, or more tokens for 480M, to get a real scale axis.
2. Rescore the instruction-template probe using only the first answer token, or with an answer-prefix
   prompt, to separate format drift from knowledge.
3. Drop the constant-answer tasks from any reported use of the paper's suite.
