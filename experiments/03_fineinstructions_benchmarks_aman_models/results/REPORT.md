# Experiment 03: FineInstructions benchmarks on Aman's 135M models

Aman's `raw_135m` (raw documents) and `sft_low_135m` (the same sources as ChatML instruction/answer pairs), both SmolLM2-135M trained from random init, evaluated with the FineInstructions paper's protocol (arXiv:2601.22146, Table 1): MixEval, MT-Bench-101 (single-turn) and AlpacaEval 2.0. Every prompt, for both arms, is wrapped in ChatML (`<|im_start|>user ... <|im_end|><|im_start|>assistant`) (`sft_low`'s training format; the paper would prompt the raw arm with `Instruction:`/`Answer:`), decoded greedily, at most 512 new tokens inside a 2048-token context. Differences are `sft_low - raw`, paired over items, 95% bootstrap CIs (2000 resamples). One training seed per arm.

## MixEval 2024-08-11 (parser/judge: gpt-5.4-mini-2026-03-17; accuracy %)

| model | Standard | Hard | Std free-form | Std MC | Hard free-form | Hard MC | unparsed |
|---|---|---|---|---|---|---|---|
| raw | **23.9** | **15.8** | 5.3 | 42.6 | 5.4 | 26.2 | 3 |
| sft_low | **36.7** | **25.7** | 24.7 | 48.7 | 16.8 | 34.6 | 17 |


Paired difference `sft_low - raw` in accuracy points:

| split | n | Δ | 95% CI |
|---|---|---|---|
| Standard | 3995 | +12.76 | [+11.04, +14.37] |
| Hard | 1000 | +9.87 | [+6.94, +12.82] |


Most-picked multiple-choice option: raw picks A for 65%; sft_low picks A for 40%.

## MT-Bench-101, single-turn (judge: gpt-5.4-mini-2026-03-17; 1-10)

| model | overall | turn mean | CM | SI | AR | TS | CC | CR | FR | SC | SA | MR | GR | IC | PI | turns scored |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | **1.22** | 1.69 | 1.07 | 1.01 | 1.52 | 1.00 | 1.07 | 1.46 | 1.78 | 1.27 | 1.48 | 1.02 | 1.01 | 1.09 | 1.00 | 3609/3615 |
| sft_low | **1.86** | 2.46 | 1.81 | 1.15 | 1.79 | 1.15 | 1.44 | 2.77 | 3.23 | 1.46 | 4.41 | 1.04 | 1.16 | 1.67 | 1.16 | 3612/3615 |


Paired difference `sft_low - raw` in the official score: **+0.653** [+0.582, +0.730] (dialogues resampled within task). Official aggregation: a dialogue scores its worst turn, a task averages its dialogues, overall averages the 13 tasks.

## AlpacaEval 2.0 head-to-head (judge: `weighted_alpaca_eval_gpt-4o-2024-11-20`)

| comparison | LC win rate | raw win rate | Δ win margin | wins / losses / draws |
|---|---|---|---|---|
| sft_low vs raw | **64.1%** | 64.5% ± 1.5 | +28.8 | 516 / 285 / 0 |


The 805 AlpacaEval instructions, with `raw`'s outputs as the reference (the paper's "FI win rate"). LC = length-controlled win rate. 50% = no preference.

## Generation behaviour

| benchmark | model | prompts | emits EOS | mean new tokens | empty | prompt truncated | minutes |
|---|---|---|---|---|---|---|---|
| mixeval | raw | 4995 | 3.6% | 498 | 0.0% | 0.00% | 18.8 |
| mixeval | sft_low | 4995 | 33.2% | 379 | 0.0% | 0.00% | 18.6 |
| mtbench101 | raw | 3615 | 1.7% | 505 | 0.0% | 0.00% | 14.0 |
| mtbench101 | sft_low | 3615 | 20.2% | 434 | 0.0% | 0.00% | 14.0 |
| alpacaeval | raw | 805 | 1.7% | 504 | 0.0% | 0.00% | 3.0 |
| alpacaeval | sft_low | 805 | 7.3% | 483 | 0.0% | 0.00% | 3.0 |


Greedy, batch 16, bf16, Hugging Face transformers on one RTX 3090.
