# FineInstructions reproduction: pretraining format comparison

Re-implementation of the controlled, token-for-token experiment from *FineInstructions: Scaling Synthetic Instructions to Pre-Training Scale* (Patel, Raffel & Callison-Burch, [arXiv:2601.22146](https://arxiv.org/abs/2601.22146)), at single-GPU scale.

## 1. Data

| arm | split | tokens | source docs | instr pairs | judge>= | shards |
|---|---|---|---|---|---|---|
| pretrain | train | 1724.7M | 2,129,188 | 4,643,345 | 4 | 12 |
| pretrain | val | 166.0M | 168,422 | 400,463 | 4 | 1 |
| sft | train | 1596.8M | 2,129,188 | 4,643,345 | 4 | 12 |
| sft | val | 148.3M | 168,422 | 400,463 | 4 | 1 |

Both arms derive from the **same 2,129,188 source documents** (a document is included iff it has at least one instruction pair with Flow-Judge score >= 4, the paper's filter). Only the *format* differs.

## 2. Training runs

| run | params | token budget | steps | step reached | last train loss | tok/s | wall |
|---|---|---|---|---|---|---|---|
| A - standard pretraining on raw documents | 135M | 1.00B | 7629 | 7620 | 3.242 | 38.5k | 7.2h |
| B - SFT-format pretraining from scratch (FineInstructions) | 135M | 1.00B | 7629 | 7620 | 2.597 | 38.6k | 7.3h |
| C - pretrain then short SFT stage (classic pipeline) | 135M | 0.05B | 381 | 380 | 2.697 | 38.7k | 0.4h |

### Held-out perplexity during training (last eval)

| run | step | pretrain_val ppl | sft_val ppl |
|---|---|---|---|
| arm_a_pretrain | 7629 | 15.79 | 14.97 |
| arm_b_sft_from_scratch | 7629 | 17.90 | 9.90 |
| arm_c_pretrain_then_sft | 381 | 16.26 | 10.43 |

## 3. Paper protocol: external benchmarks

The paper's Table 1 evaluation, run on benchmarks none of the arms trained on. Every prompt is wrapped in the `Instruction: ...\n\nAnswer: ` template (the paper uses it for the raw-pretrained baseline too) and decoded greedily, up to 512 new tokens.

### MixEval 2024-08-11 (judge/parser: gpt-5-mini-2025-08-07; accuracy %)

| model | Standard | Hard | Std free-form | Std MC | Hard free-form | Hard MC | unparsed |
|---|---|---|---|---|---|---|---|
| arm_a_pretrain | **23.4** | **16.9** | 5.2 | 41.5 | 4.7 | 29.0 | 1 |
| arm_b_sft_from_scratch | **26.3** | **18.3** | 9.1 | 43.6 | 7.2 | 29.4 | 2 |
| arm_c_pretrain_then_sft | **29.2** | **20.2** | 7.5 | 50.9 | 6.2 | 34.2 | 2 |

n = 3995 (Standard), 1000 (Hard). Official MixEval scoring: free-form answers get a 0-1 correctness score against the gold answers, multiple-choice answers have the chosen option extracted, and the split score is the sample-weighted mean. `unparsed` verdicts get the official random fallback. For reference, chance on the multiple-choice half is roughly 25-35%.

Paired difference in accuracy points, with a 95% bootstrap CI over items:

| comparison | split | Δ accuracy | 95% CI |
|---|---|---|---|
| arm_b_sft_from_scratch − arm_a_pretrain | Standard | +2.97 | [+1.52, +4.61] |
| arm_b_sft_from_scratch − arm_a_pretrain | Hard | +1.45 | [-1.49, +4.29] |
| arm_b_sft_from_scratch − arm_c_pretrain_then_sft | Standard | -2.86 | [-4.35, -1.33] |
| arm_b_sft_from_scratch − arm_c_pretrain_then_sft | Hard | -1.89 | [-4.73, +0.94] |

### MT-Bench-101, single-turn (judge: gpt-5-mini-2025-08-07; 1-10)

| model | overall | turn mean | CM | SI | AR | TS | CC | CR | FR | SC | SA | MR | GR | IC | PI | turns scored |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm_a_pretrain | **1.14** | 1.52 | 1.02 | 1.07 | 1.20 | 1.12 | 1.18 | 1.15 | 1.36 | 1.23 | 1.44 | 1.00 | 1.06 | 1.01 | 1.00 | 3615/3615 |
| arm_b_sft_from_scratch | **1.26** | 1.68 | 1.20 | 1.13 | 1.25 | 1.08 | 1.24 | 1.68 | 1.86 | 1.04 | 1.74 | 1.02 | 1.13 | 1.04 | 1.00 | 3615/3615 |
| arm_c_pretrain_then_sft | **1.22** | 1.73 | 1.10 | 1.14 | 1.24 | 1.19 | 1.26 | 1.43 | 1.70 | 1.01 | 1.57 | 1.00 | 1.07 | 1.07 | 1.00 | 3615/3615 |

Paired difference in the official score, with a 95% bootstrap CI (dialogues resampled within each task):

| comparison | Δ overall | 95% CI |
|---|---|---|
| arm_b_sft_from_scratch − arm_a_pretrain | +0.120 | [+0.080, +0.159] |
| arm_b_sft_from_scratch − arm_c_pretrain_then_sft | +0.047 | [+0.009, +0.084] |

Official rubrics and aggregation (OpenCompass): each judged turn is scored 1-10, a dialogue takes its worst turn, a task averages its dialogues, and `overall` averages the 13 tasks. `turn mean` (not official) averages all judged turns without the worst-turn rule. 'Single-turn' (as in the paper): each judged turn is one prompt holding the gold earlier turns plus the current user message, and the model answers once.

### AlpacaEval 2.0 head-to-head (judge: `weighted_alpaca_eval_gpt-4o-2024-11-20`)

| comparison | LC win rate | raw win rate | Δ win margin | wins / losses / draws |
|---|---|---|---|---|
| arm_b_sft_from_scratch vs arm_a_pretrain | **59.1%** | 60.1% ± 1.5 | +21.8 | 489 / 314 / 0 |
| arm_b_sft_from_scratch vs arm_c_pretrain_then_sft | **55.8%** | 58.0% ± 1.6 | +15.0 | 461 / 341 / 0 |

805 AlpacaEval instructions, with the baseline arm's outputs as the reference, as in the paper's "FI win rate" column. LC = length-controlled win rate (Dubois et al., 2024). Δ win margin = wins minus losses, in points. AlpacaEval drops the few judgments where neither `m` nor `M` is among gpt-4o's top-5 tokens, so n is slightly under 805.

### Generation behaviour on the external prompts

| benchmark | model | emits EOS | mean new tokens | starts new Instruction: | empty | prompt truncated |
|---|---|---|---|---|---|---|
| alpacaeval | arm_a_pretrain | 0.00 | 512 | 0.00 | 0.00 | 0.000 |
| alpacaeval | arm_b_sft_from_scratch | 0.22 | 409 | 0.00 | 0.00 | 0.000 |
| alpacaeval | arm_c_pretrain_then_sft | 0.10 | 469 | 0.00 | 0.00 | 0.000 |
| mixeval | arm_a_pretrain | 0.00 | 507 | 0.00 | 0.00 | 0.003 |
| mixeval | arm_b_sft_from_scratch | 0.20 | 421 | 0.00 | 0.00 | 0.003 |
| mixeval | arm_c_pretrain_then_sft | 0.07 | 479 | 0.00 | 0.00 | 0.003 |
| mtbench101 | arm_a_pretrain | 0.00 | 510 | 0.00 | 0.00 | 0.000 |
| mtbench101 | arm_b_sft_from_scratch | 0.27 | 393 | 0.00 | 0.00 | 0.000 |
| mtbench101 | arm_c_pretrain_then_sft | 0.07 | 479 | 0.00 | 0.00 | 0.000 |

Output is cut where a model starts a new `Instruction:` pair, since what follows is a self-written prompt and not the answer.

**Deviations from the paper's evaluation:** AlpacaEval is judged by `gpt-4o-2024-11-20` instead of GPT-4-Turbo, which OpenAI has retired; the prompt and logprob scoring are the official AlpacaEval 2.0 ones. Generation is capped at 512 new tokens, because the models have a 1024-token context. Longer prompts are left-truncated so the `Answer:` cue survives. 135M parameters and 1B tokens, against the paper's 1.8B and ~23-300B.

## Supplementary: in-distribution diagnostics (not the paper's protocol)

Sections 4-7 are kept as diagnostics only. Perplexity and log-likelihood multiple choice are metrics the paper explicitly declines to use, and the prompts in sections 6-7 are held-out FineInstructions pairs: the same synthetic distribution arm B trains on, so those comparisons favour B by construction. Use section 3 for conclusions.

## 4. Cross-format held-out perplexity

**scope: all_tokens**

| model | pretrain_val | sft_val |
|---|---|---|
| arm_a_pretrain | 16.11 | 15.63 |
| arm_b_sft_from_scratch | 18.17 | 10.35 |
| arm_c_pretrain_then_sft | 16.57 | 10.92 |

**scope: answer_tokens_only**

| model | sft_val |
|---|---|
| arm_a_pretrain | 13.62 |
| arm_b_sft_from_scratch | 10.35 |
| arm_c_pretrain_then_sft | 10.38 |

## 5. Zero-shot benchmarks (length-normalized log-likelihood)

**prompt format: instruction** (acc_norm %)

| model | arc_challenge | arc_easy | boolq | hellaswag | lambada | openbookqa | piqa | sciq | winogrande | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| arm_a_pretrain | 25.4 | 42.0 | 53.6 | 36.2 | - | 24.4 | 60.4 | 51.2 | - | **41.9** |
| arm_b_sft_from_scratch | 24.7 | 37.8 | 63.0 | 36.6 | - | 25.2 | 59.8 | 45.8 | - | **41.8** |
| arm_c_pretrain_then_sft | 26.4 | 38.2 | 62.8 | 37.8 | - | 26.6 | 62.0 | 49.8 | - | **43.4** |

**prompt format: raw** (acc_norm %)

| model | arc_challenge | arc_easy | boolq | hellaswag | lambada | openbookqa | piqa | sciq | winogrande | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| arm_a_pretrain | 24.1 | 40.6 | 51.8 | 37.0 | 19.0 | 22.4 | 62.4 | 50.6 | 51.4 | **39.9** |
| arm_b_sft_from_scratch | 26.1 | 39.8 | 62.8 | 35.4 | 21.2 | 26.4 | 58.0 | 46.4 | 49.8 | **40.7** |
| arm_c_pretrain_then_sft | 24.4 | 37.8 | 59.2 | 37.2 | 20.2 | 23.8 | 61.8 | 49.4 | 51.6 | **40.6** |

## 6a. Free-form instruction following, held-out FineInstructions prompts (`generations_bare.json`, prompt_style=bare)

| model | token_f1 | rouge_l | terminated_frac | mean_new_tokens | distinct_3gram | echoes_instruction_frac | empty_frac |
|---|---|---|---|---|---|---|---|
| arm_a_pretrain | 0.158 | 0.139 | 0.000 | 256.000 | 0.154 | 0.000 | 0.000 |
| arm_b_sft_from_scratch | 0.208 | 0.182 | 0.020 | 251.933 | 0.234 | 0.000 | 0.000 |
| arm_c_pretrain_then_sft | 0.190 | 0.164 | 0.080 | 242.780 | 0.231 | 0.000 | 0.007 |

`terminated_frac` = fraction of generations that emitted EOS instead of running to the token cap (an instruction-following model knows when to stop). `echoes_instruction_frac` = fraction that emitted a new `Instruction:` header (a raw LM continuing the document rather than answering).

## 6b. Free-form instruction following, held-out FineInstructions prompts (`generations_template.json`, prompt_style=template)

| model | token_f1 | rouge_l | terminated_frac | mean_new_tokens | distinct_3gram | echoes_instruction_frac | empty_frac |
|---|---|---|---|---|---|---|---|
| arm_a_pretrain | 0.149 | 0.135 | 0.000 | 256.000 | 0.245 | 0.000 | 0.000 |
| arm_b_sft_from_scratch | 0.191 | 0.168 | 0.260 | 198.380 | 0.415 | 0.000 | 0.000 |
| arm_c_pretrain_then_sft | 0.200 | 0.176 | 0.140 | 229.380 | 0.239 | 0.000 | 0.000 |

`terminated_frac` = fraction of generations that emitted EOS instead of running to the token cap (an instruction-following model knows when to stop). `echoes_instruction_frac` = fraction that emitted a new `Instruction:` header (a raw LM continuing the document rather than answering).

## 7. LLM-as-judge on held-out FineInstructions prompts (model: claude-opus-5-5)

**Pairwise win rate** (arm_a_pretrain vs arm_b_sft_from_scratch, both orientations, n=150):

| arm_a_pretrain | arm_b_sft_from_scratch | tie | orientation agreement |
|---|---|---|---|
| 21.0% | 68.7% | 10.3% | 89% |

**Absolute helpfulness (1-10):**

| model | mean score | n |
|---|---|---|
| arm_a_pretrain | 1.63 | 150 |
| arm_b_sft_from_scratch | 2.15 | 150 |
| arm_c_pretrain_then_sft | 2.13 | 150 |

