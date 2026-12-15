# Comparison of the three instruction-pretraining experiments

Reviewed 2026-11-12. Your current working tree is on `aman/initial-experiment`; it includes substantial untracked implementation and is not equivalent to the committed branch alone. The downloaded experiment is `/Users/I576044/Downloads/exp02_pt_vs_sft_2026-11-12`. Ansh's branch was inspected at `0cc87398d89b2edc7bc5207aa4f839d33156582f`, using an archive without changing your checkout. This comparison uses code, saved configs, manifests and reported results; it does not independently rerun training or evaluation.

**Your experiment is closer to Ansh's in training objective; exp02 is a materially different intervention.** All three compare raw source text with synthetic instructions derived from FineInstructions/Nemotron, using the SmolLM2-135M architecture and random initialization for the primary arms. But they differ in which sources and pairs survive, which tokens receive loss, how examples share context, and what budget is matched. Synthetic answers also change the content presented to the model: none is merely a formatting change to otherwise identical text.

**Separate your completed experiment from your new corpus.** Your saved model evaluations describe approximately 2.690B raw / 2.624B SFT-low training tokens. The new corpus contains 50,000,000,093 raw / 48,755,111,445 SFT-low training tokens, with 57,334,152 matched training sources. Its completion manifest establishes data preparation, not completed 50B model training. Its source-selection order also differs from the earlier SQLite pipeline.

| Design choice | Your work | Ansh | exp02 |
|---|---|---|---|
| Primary arms | Raw; SFT-low, both from scratch | A: raw; B: instruction format, both from scratch | PT: raw; SFT: ChatML, both from scratch |
| Additional control | Earlier high-bracket validation rendering; no trained raw→SFT control evidenced here | C: A's final model plus 50M SFT tokens | Raw model with SFT's supervised-target budget |
| Completed main-run budget | ~2.690B raw, ~2.624B low; one pass per arm | ~1B each; partial pass | 2.690B processed input tokens each; SFT repeats ~1.176 epochs |
| SFT loss | All real next-token targets, including questions and template | All tokens, including questions and template | Answer and ending tokens only; question/template targets masked |
| SFT format | ChatML; multiple selected QA pairs per source row | Plain `Instruction: …` / `Answer: …`, then EOS | ChatML; each QA pair is a separate example with boundary EOS tokens |
| Source/pair selection | Both plain-QA length brackets must exist within ±10%; export closest lower subset | At least one pair with Flow-Judge ≥4; use passing pairs | Flow-Judge ≥4, nonempty QA and each SFT example must fit 2048 |
| What is source-matched? | Same selected sources, one full pass each; approximately equal tokens | Same candidate pool, different realized window subsets | Same selected document set and initial document ordering; different repetition |
| Context/packing | 2048, wrapped packing; examples may split and attend across boundaries | 1024, flat packed windows; examples may split and attend across boundaries | 2048; QA examples kept intact, attention isolated per example, positions reset |
| Storage | Resumable raw/SFT-low JSONL shards, S3 publication and manifests | Flat token memmaps plus optional answer masks | Packed token/flag arrays plus document/example metadata |

Your `sft_low` means **lower token-length bracket**, not lower quality. Selection measures plain `Question: … / Answer: …` renderings before ChatML conversion. ChatML overhead can make the final SFT row longer than its raw counterpart. Unlike your pipeline, both teammates use the supplied quality scores. That is a meaningful filtering difference, not proof that all their retained answers are correct. Your sampled 50B audit found grounding errors, question/answer mismatches and copied irrelevant material.

Your current builder merges noncontiguous source groups within a shard, deduplicates normalized raw content, assigns train/validation by content hash, and keeps the first qualifying cross-shard occurrence. It intentionally does not aggregate every question across all shards. Ansh's grouping code assumes contiguous source groups; exp02 also groups contiguous runs and counts repeated IDs without implementing your global content-selection policy. Their smaller builds therefore should not be assumed to have the same duplicate handling as your completed 50B build. A separate validation shard alone does not prove absence of duplicate content.

Sources: [your data policy](data_preparation.md), [your builder](../src/instruction_pretraining/stream_jsonl.py), [50B audit](../artifacts/quality-audit-50b/REPORT.md), [Ansh's preparation code](../artifacts/experiment-comparison/ansh/experiments/01_fineinstructions_replication/src/data/prepare_data.py), [exp02 protocol](/Users/I576044/Downloads/exp02_pt_vs_sft_2026-11-12/code/README.md).

**The training recipes differ substantially.** These differences prevent attributing cross-project score differences to data alone.

| Setting | Your JSONL notebook | Ansh A/B | exp02 actual runs |
|---|---|---|---|
| Hardware per arm | 2 × p5en.48xlarge, 16 GPUs | 1 × RTX 3090 | 1 × H200 |
| Tokens per optimizer step | 262,144 | 131,072 | 262,144 |
| Peak learning rate | 0.0006 | 0.0015 | 0.004 |
| Schedule | WSD: 2% warmup, 78% stable, 20% cosine decay | 2% warmup, then cosine | 10% warmup, then cosine |
| Final LR / peak | 0.1 | 0.1 | 0.1 |
| Attention implementation | FlashAttention 4 | SDPA | FlexAttention with example masks |
| In-training eval | Every 1000 steps | Every 500 | Every 250; accessibility every 1000 |
| Checkpoints | Notebook requests every 500 | Every 500; overwrite latest, final HF export | Every 1000; snapshots at 10/25/50/75% and final |
| Tracking | MLflow | Local metrics/report files | W&B and local metrics |
| Initialization seed | 42 | 0 | 0 |

All use AdamW with β=(0.9, 0.95), weight decay 0.1 and gradient clipping 1.0. However, matching optimizer names does not make the optimization identical: learning rates, schedules, precision paths, initialization implementations and data order differ. FA4 versus FlexAttention is primarily an implementation choice; permitting versus blocking cross-example attention changes the learning problem itself.

There is configuration drift in your working tree: the static JSONL YAML has `dp_size: 8`, accumulation 2 and saving every 100 steps; the launch notebook generates `dp_size: 16`, accumulation 1 and saving every 500. Both yield the same nominal global token batch. The table uses the notebook associated with your two-instance setup, and your evaluation report documents 500-step checkpoints. Exact historical runtime claims should ultimately use each job's archived resolved config. exp02's README originally designed for two H200s, but its saved configs show one GPU and accumulation 2. Ansh's report documents an interruption at step 5020, followed by a step-5000 restart without optimizer moments and a short re-warmup; that is an optimization asymmetry worth retaining in the interpretation.

The tokenizer finding from your audit is shared with exp02: the parsed `models/pt/tokenizer.json` in that bundle is identical to your 50B exported tokenizer JSON. Both contain a ByteLevel-only pre-tokenizer, whereas the pinned published reference has an additional digit-splitting stage. This is not evidence of a tokenizer difference between those two saved assets. Use each checkpoint's actual tokenizer when comparing models; Ansh's loader requests the published tokenizer and no equivalent saved artifact was established in this review.

Sources: [your launch notebook](../training/run_pretrain_job.ipynb), [your raw recipe](../training/training_scripts/recipes/SmolLM2-135M-jsonl-raw.yaml), [your trainer](../training/training_scripts/pretrain.py), [Ansh's setup and deviations](../artifacts/experiment-comparison/ansh/experiments/01_fineinstructions_replication/README.md), [exp02 resolved SFT config](/Users/I576044/Downloads/exp02_pt_vs_sft_2026-11-12/training_logs/sft/config.json).

**The results are compatible with a prompt-dependent effect, but do not establish a universal SFT advantage.** Your evaluations cover numeric and string-operation ICL, instruction behavior, perplexity, standard harness tasks, MMLU and IFEval. Ansh emphasizes perplexity, small custom benchmark subsets and judged generation. exp02 has full-task harness evaluation in both plain and chat formats, intermediate snapshots and paired-item uncertainty estimates. Its separate accessibility probe asks whether questions improve answer likelihood more for seen-source than unseen-source documents; that differs from your tests of learning a rule from demonstrations. Its final seen-minus-unseen gains are near zero/slightly negative, so they do not provide a clear positive accessibility result.

I recomputed the following using the same metric names as exp02: `acc_norm` for ARC-Challenge, HellaSwag, PIQA and OpenBookQA; `acc` for ARC-Easy, SciQ and WinoGrande. Scores are percentages, with an unweighted seven-task average. Your inputs are the saved `results_manual.json` summaries. This aligns metric selection, not evaluation backend, BOS handling, task versions, precision or item-level provenance.

| Task | Your raw | Your SFT-low | exp02 PT, plain | exp02 SFT, plain |
|---|---:|---:|---:|---:|
| ARC-Easy | 51.64 | 51.18 | 52.31 | 48.95 |
| ARC-Challenge | 25.77 | 26.11 | 26.37 | 26.28 |
| HellaSwag | 33.21 | 32.48 | 34.58 | 33.73 |
| PIQA | 63.76 | 64.04 | 64.64 | 63.22 |
| OpenBookQA | 32.20 | 30.00 | 31.20 | 30.00 |
| SciQ | 73.80 | 76.10 | 79.00 | 73.30 |
| WinoGrande | 50.67 | 51.62 | 51.22 | 50.20 |
| **Average** | **47.29** | **47.36** | **48.47** | **46.52** |

Your aggregate difference is numerically tiny (+0.07 points); this alone is not a statistical equivalence test. exp02 reports SFT−PT of −1.9 ±0.9 points in plain format, but +1.5 ±1.0 in chat format (paired 95% intervals). Comparing its SFT-chat score with its PT-plain score still favors PT by about 3.5 points. Its supervised-token control narrows the plain-format deficit but does not eliminate it. That control uses a smaller raw prefix and less compute, so it does not isolate loss masking by itself.

Ansh reports roughly similar custom benchmark averages and a strong pairwise preference for SFT B over raw A: 68.7% versus 21.0%, with 10.3% ties on 150 prompts. Absolute helpfulness remains low, 2.15/10 versus 1.63/10. Its benchmark subsets, prompts and metric conventions differ; its headline averages should not be placed alongside the table as a common leaderboard. Its C arm is useful for the practical question of whether short post-training suffices, but consumes 5% more tokens than A/B.

Your behavior result is also narrower than a blanket instruction-following improvement: SFT-low echoes less, while your small instruction suite's greedy accuracy is 0.333 for raw, 0.267 for plain SFT-low and 0.333 for chat SFT-low. Saved strict-prompt IFEval is 0.150 raw versus 0.118 low. Numeric ICL is nearly tied and many harder operations are at floor. Your missing intermediate checkpoints prevent reconstructing the intended acquisition curve; exp02 retains a useful multi-point trajectory. Across all three, one seed and small-model limitations constrain general conclusions.

Sources: [your eval report](eval_report.md), [aligned score data](../artifacts/experiment-comparison/aligned_metrics.json), [Ansh's results](../artifacts/experiment-comparison/ansh/experiments/01_fineinstructions_replication/results/REPORT.md), [exp02 results](/Users/I576044/Downloads/exp02_pt_vs_sft_2026-11-12/evals/report.md), [exp02 trajectory](/Users/I576044/Downloads/exp02_pt_vs_sft_2026-11-12/evals/trajectory.md), [exp02 scoring implementation](/Users/I576044/Downloads/exp02_pt_vs_sft_2026-11-12/code/scripts/benchmarks.py).

**What to carry forward.** Your work contributes the large, paired JSONL corpus, resilient source handling and a full-sequence instruction-pretraining comparison. Ansh contributes a conventional raw→SFT reference. exp02 contributes answer-only training, boundary-isolated packing and a stronger shared evaluation protocol. For a clean next comparison, keep one selected corpus/tokenizer, seed, schedule and packing rule fixed; compare raw/full-loss, ChatML/full-loss and ChatML/answer-only. Add a raw→SFT control with its extra budget explicitly accounted for. Evaluate every model on identical items in both plain and trained instruction formats, preserve per-item outputs and multiple checkpoints, and repeat seeds where feasible. Treat quality filtering and packing isolation as separate ablations rather than changing them alongside the loss objective.
