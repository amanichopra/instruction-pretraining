# Experiment 01 re-judged with gpt-5.4-mini: B vs C

Aman's `raw_135m` (raw documents) and `sft_low_135m` (the same sources as ChatML instruction/answer pairs), both SmolLM2-135M trained from random init, evaluated with the FineInstructions paper's protocol (arXiv:2601.22146, Table 1): MixEval, MT-Bench-101 (single-turn) and AlpacaEval 2.0. Every prompt is wrapped in the ChatML template (`sft_low`'s training format; the paper uses the instruction arm's template for both arms), decoded greedily, at most 512 new tokens inside a 2048-token context. Differences are `arm_b_sft_from_scratch - arm_c_pretrain_then_sft`, paired over items, 95% bootstrap CIs (2000 resamples). One training seed per arm.

## MixEval 2024-08-11 (parser/judge: gpt-5.4-mini-2026-03-17; accuracy %)

| model | Standard | Hard | Std free-form | Std MC | Hard free-form | Hard MC | unparsed |
|---|---|---|---|---|---|---|---|
| arm_c_pretrain_then_sft | **31.4** | **19.0** | 12.0 | 50.8 | 9.3 | 28.6 | 0 |
| arm_b_sft_from_scratch | **29.7** | **19.1** | 13.9 | 45.6 | 10.4 | 27.8 | 0 |


Paired difference `arm_b_sft_from_scratch - arm_c_pretrain_then_sft` in accuracy points:

| split | n | Δ | 95% CI |
|---|---|---|---|
| Standard | 3995 | -1.66 | [-3.19, -0.07] |
| Hard | 1000 | +0.12 | [-2.62, +2.91] |


Most-picked multiple-choice option: arm_c_pretrain_then_sft picks A for 43%; arm_b_sft_from_scratch picks A for 49%.

## MT-Bench-101, single-turn (judge: gpt-5.4-mini-2026-03-17; 1-10)

| model | overall | turn mean | CM | SI | AR | TS | CC | CR | FR | SC | SA | MR | GR | IC | PI | turns scored |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm_c_pretrain_then_sft | **1.36** | 1.66 | 1.09 | 1.01 | 1.26 | 1.10 | 1.21 | 1.38 | 1.65 | 1.10 | 3.63 | 1.01 | 1.08 | 1.17 | 1.00 | 3614/3615 |
| arm_b_sft_from_scratch | **1.40** | 1.64 | 1.23 | 1.02 | 1.25 | 1.01 | 1.16 | 1.84 | 2.37 | 1.20 | 3.07 | 1.01 | 1.03 | 1.07 | 1.00 | 3612/3615 |


Paired difference `arm_b_sft_from_scratch - arm_c_pretrain_then_sft` in the official score: **+0.041** [-0.026, +0.109] (dialogues resampled within task). Official aggregation: a dialogue scores its worst turn, a task averages its dialogues, overall averages the 13 tasks.

## Generation behaviour

| benchmark | model | prompts | emits EOS | mean new tokens | empty | prompt truncated | minutes |
|---|---|---|---|---|---|---|---|
| mixeval | arm_c_pretrain_then_sft | 4995 | 6.6% | 479 | 0.0% | 0.28% | 8.1 |
| mixeval | arm_b_sft_from_scratch | 4995 | 19.6% | 421 | 0.0% | 0.28% | 8.1 |
| mtbench101 | arm_c_pretrain_then_sft | 3615 | 7.2% | 479 | 0.0% | 0.00% | 6.1 |
| mtbench101 | arm_b_sft_from_scratch | 3615 | 26.5% | 393 | 0.0% | 0.00% | 6.1 |


Greedy, batch 16, bf16, Hugging Face transformers on one RTX 3090.
