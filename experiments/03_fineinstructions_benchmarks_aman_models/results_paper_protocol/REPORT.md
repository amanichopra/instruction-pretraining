# Experiment 03b: paper protocol, raw prompted with Instruction:/Answer:

Aman's `raw_135m` (raw documents) and `sft_low_135m` (the same sources as ChatML instruction/answer pairs), both SmolLM2-135M trained from random init, evaluated with the FineInstructions paper's protocol (arXiv:2601.22146, Table 1): MixEval, MT-Bench-101 (single-turn) and AlpacaEval 2.0. Each arm is prompted in its own format, as in the paper (§4.3): `raw` in `Instruction: {prompt}\n\nAnswer: `; `sft_low` in ChatML (`<|im_start|>user ... <|im_end|><|im_start|>assistant`), decoded greedily, at most 512 new tokens inside a 2048-token context. Differences are `sft_low - raw`, paired over items, 95% bootstrap CIs (2000 resamples). One training seed per arm.

## MixEval 2024-08-11 (parser/judge: gpt-5.4-mini-2026-03-17; accuracy %)

| model | Standard | Hard | Std free-form | Std MC | Hard free-form | Hard MC | unparsed |
|---|---|---|---|---|---|---|---|
| raw | **25.5** | **16.7** | 14.1 | 36.9 | 9.7 | 23.6 | 1 |
| sft_low | **36.7** | **25.7** | 24.7 | 48.7 | 16.8 | 34.6 | 17 |


Paired difference `sft_low - raw` in accuracy points:

| split | n | Δ | 95% CI |
|---|---|---|---|
| Standard | 3995 | +11.15 | [+9.39, +12.85] |
| Hard | 1000 | +9.01 | [+6.03, +11.94] |


Most-picked multiple-choice option: raw picks A for 70%; sft_low picks A for 40%.

## MT-Bench-101, single-turn (judge: gpt-5.4-mini-2026-03-17; 1-10)

| model | overall | turn mean | CM | SI | AR | TS | CC | CR | FR | SC | SA | MR | GR | IC | PI | turns scored |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | **1.60** | 2.30 | 1.54 | 1.17 | 1.77 | 1.60 | 1.63 | 1.96 | 2.38 | 1.39 | 2.90 | 1.02 | 1.07 | 1.37 | 1.02 | 3614/3615 |
| sft_low | **1.86** | 2.46 | 1.81 | 1.15 | 1.79 | 1.15 | 1.44 | 2.77 | 3.23 | 1.46 | 4.41 | 1.04 | 1.16 | 1.67 | 1.16 | 3612/3615 |


Paired difference `sft_low - raw` in the official score: **+0.259** [+0.179, +0.340] (dialogues resampled within task). Official aggregation: a dialogue scores its worst turn, a task averages its dialogues, overall averages the 13 tasks.

## AlpacaEval 2.0 head-to-head (judge: `weighted_alpaca_eval_gpt-4o-2024-11-20`)

| comparison | LC win rate | raw win rate | Δ win margin | wins / losses / draws |
|---|---|---|---|---|
| sft_low vs raw | **54.1%** | 55.0% ± 1.6 | +9.0 | 437 / 365 / 2 |


The 805 AlpacaEval instructions, with `raw`'s outputs as the reference (the paper's "FI win rate"). LC = length-controlled win rate. 50% = no preference.

## Generation behaviour

| benchmark | model | prompts | emits EOS | mean new tokens | empty | prompt truncated | minutes |
|---|---|---|---|---|---|---|---|
| mixeval | raw | 4995 | 0.2% | 512 | 0.0% | 0.00% | 18.7 |
| mixeval | sft_low | 4995 | 33.2% | 379 | 0.0% | 0.00% | 18.6 |
| mtbench101 | raw | 3615 | 0.1% | 512 | 0.0% | 0.00% | 14.1 |
| mtbench101 | sft_low | 3615 | 20.2% | 434 | 0.0% | 0.00% | 14.0 |
| alpacaeval | raw | 805 | 0.0% | 512 | 0.0% | 0.00% | 3.0 |
| alpacaeval | sft_low | 805 | 7.3% | 483 | 0.0% | 0.00% | 3.0 |


Greedy, batch 16, bf16, Hugging Face transformers on one RTX 3090.
