# SmolLM2-135M paired pretraining experiment

This is the executable natural-language pilot for [the research brief](research_directions.md), updated to the requested 135M architecture and 20 tokens/parameter. No full training experiment has been run or scientific result established by this implementation.

## Current workflow

These are historical notes for the earlier binary-corpus experiment. For new
raw/SFT-low datasets, use [Data preparation](data_preparation.md) and the
[JSONL training guide](jsonl_pretraining.md). The old SQLite preparation,
conversion and export commands have been removed. The binary training adapter
remains available for existing artifacts.

## Fixed experiment settings

| Setting | Value |
| --- | --- |
| Architecture | `HuggingFaceTB/SmolLM2-135M`, Llama decoder |
| Parameters | 134,515,008 (checked against instantiated architecture) |
| Initialization | Random weights using `AutoModelForCausalLM.from_config`; same seed and initial-weight SHA-256 across arms |
| Tokenizer/config revision | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` |
| Dataset revision | `fineinstructions/fineinstructions_nemotron@b1f556ec27529d09602e4dbe49de4263f5ebd068` |
| Training budget | Raw selection target 2,690,300,160 tokens (20 × parameters), retaining the whole final document; each arm trains on its own complete token total |
| Main arms | raw, sft_low, sft_high, one pass through each |
| Objective | Full-sequence causal LM loss, unit weight on every real target, including instruction tokens |
| Context | 2,048 tokens |
| Global batch | 131,072 tokens (64 sequences); micro-batch 4/GPU, accumulation inferred from GPU count |
| Optimizer | AdamW, peak LR 6e-4, betas 0.9/0.95, weight decay 0.1, clipping 1.0 |
| Schedule | 2% warmup then cosine decay to 10% of peak; provisional common pilot recipe |
| Precision | FP32 parameters/optimizer with BF16 autocast; CPU tests use FP32 |
| Seeds | Start with paired seed 42; repeat 43/44 after feasibility evaluation |
| Checkpoints | 0%, 1%, 2%, 5%, then every 5%; never prune earlier checkpoints |

20× parameters is a starting scaling heuristic, not a demonstrated optimum for this length-filtered dataset. A smaller pilot validates mechanics and evaluation feasibility, but does not replace the stated budget for the main comparison.

Full recipes derive optimizer steps from each arm's actual token count. The raw target alone is approximately 20,526 steps at the default batch size; SFT-low/high have different totals. The final batch uses only its actual non-padding token count for the global loss denominator. All real targets, including questions and EOS, receive loss. Warmup is 2% of each run and cosine decay spans that run, so the schedule shape matches while update counts differ.

## Matched documents with SFT lengths on either side

The primary comparison is now **one complete pass through each rendering**, with approximately matched token counts. Use the [local preparation guide](data_preparation.md).

1. Read contiguous source-ID groups directly from each shard, retaining groups across Arrow batch boundaries. Require raw text and valid instruction/answer pairs; reject repeated groups or IDs shared across consumed shards. Deduplicate identical pairs and normalized source texts, and split sources into train/validation.
2. Tokenize with the pinned SmolLM2 tokenizer, including question/answer delimiters and one EOS per document or pair.
3. For each source, find the complete-pair subset closest to raw length from below and the subset closest from above. Require 90% ≤ low/raw < 100% and 100% < high/raw ≤ 110%. Reject the source if either subset is absent. There is no repetition or pair truncation. The two subsets can overlap but need not be nested.
4. Select qualifying training sources in seeded shard order and original document order within each shard until whole raw documents reach 20 × model parameters. Include the complete final document and record its overshoot. Validation tokens do not count toward this target.
5. Emit raw.bin, sft_low.bin and sft_high.bin with one shared sources.jsonl index. Retain each variant's selected pair hashes, template IDs and token lengths. All three arms have exactly the same source IDs and split assignments.

The subset search uses exact integer-bitset subset sums, with deterministic tie-breaking from the stable pair-hash order. It selects by length, not semantic quality. The tolerance is configurable with --sft-token-tolerance; 0.1 is the agreed default. Every admitted source, including validation sources, must support both variants. This deliberately filters the source population: documents with one pair, insufficient generated text, or incompatible pair lengths are excluded. Do not describe it as an unbiased sample of FineInstructions.

Training uses paired_sampling=single_pass. Each arm reads every token of every selected document/pair once. The document order is shared, but token positions and per-checkpoint document coverage differ between arms. Packing can split a pair across context windows while retaining all its tokens. Attention resets at block boundaries and can cross document boundaries within a packed block. EOS supplies the predecessor input for the first target of each source. Padding does not count toward any budget.

This removes differences in additional dataset passes, but several generated questions can still revisit the same facts. It also does not isolate formatting from facts omitted or introduced during generation. Low/high variants differ in selected pairs as well as length; they are sensitivity comparisons, not a pure intervention on compute. Compare downstream scores on identical evaluations and report actual token totals, selected-pair counts and the source filter.

### Build locally

Use the [single local build command](data_preparation.md). It writes raw/SFT-low JSONLs directly, retaining per-document bracket selection
but using seeded shard order instead of the original global SQLite sort.
Binary-corpus recipes below describe historical runs; the old SQLite module
entry points remain available only for existing preparation workflows.

Full recipes use token_budget=0 and max_steps=-1 to derive the actual one-pass totals. tokens_per_parameter=20 validates the nominal raw selection target against the actual model, not the SFT totals. Full mode in the launch notebook verifies the bracketed manifest and submits raw, sft_low and sft_high jobs.

The source_balanced sampler remains for old smoke corpora. The earlier exact-budget raw_once recipes are retained under the raw-raw-once and sft-raw-once filenames for historical use; they are not this comparison.

## Splits, quality and provenance

Hash-split normalized source content into train/validation before training, keeping every rendering together (98/2 by default). Exact duplicates are removed before splitting. The older SQLite builder optionally accepts `--groups groups.json` with frozen `{warc_record_id: near_duplicate_group}` assignments, with connected components unioned through identical raw texts. Without that map, near-duplicate leakage is **not** ruled out: label results an exact-deduplicated pilot. No automatic semantic grouping or held-out template-family claim is made.

The shard list is shuffled with a fixed seed before selecting a bounded number of shards. This is a cluster sample, not a uniform sample of all document rows. The former direct reader assumed complete source groups within shards. Metadata and ID columns in two real shards support this structure; runtime checks enforce contiguous IDs, present raw text and disjoint IDs across consumed shards. Unprocessed shards are not globally audited, so unseen additional pairs elsewhere are not ruled out. The manifest records this scope, consumed shard hashes and dataset revision. The original globally sorted SQLite path uses a different source order.

This first pipeline is explicitly **unjudged**. It validates required fields but does not apply the separately published judge scores. Source IDs, template IDs, source content hashes, tokenizer/config revision, split groups, token lengths, corpus file hashes, checkpoint hashes, software versions and training source hashes are retained. Do not mix it with judged results under one treatment label. The manifest rejects changed corpus artifacts at training/evaluation startup.

## Checkpoints and evaluation

A checkpoint includes an HF model/tokenizer, optimizer and per-rank RNG state, run identity, actual processed tokens, exposure summary and completion marker with hashes. Resume restores these states; corpus, arm, recipe, seed and world size must match. HF Trainer restores its checkpoint state, including the step counter and checkpoint log history. Use only trusted local training checkpoints because PyTorch optimizer/RNG deserialization is not a data-only format.

SageMaker runs Accelerate across `SM_HOSTS` and all `SM_NUM_GPUS` GPUs per host, following the existing Nova launcher pattern. The recipe uses data parallelism with DeepSpeed ZeRO stage 2 and sp_size=1, matching Nova’s Trainer workflow. Each worker receives a fully replicated corpus because source schedules reference every source. Do not use `ShardedByS3Key`. Reuse the same checkpoint S3 prefix when resuming an interrupted job; cpt.py selects the latest native HF checkpoint and validates its completion marker. A failed/incomplete checkpoint directory is never treated as complete. Inspect an incomplete checkpoint before retrying; the trainer refuses to resume it.

After syncing the job’s checkpoint directory (containing checkpoint-N folders):

```bash
python -m instruction_pretraining.evaluate \
  --checkpoints runs/raw --corpus artifacts/paired \
  --output artifacts/eval-raw --probes artifacts/elemental-probes.jsonl
python -m instruction_pretraining.curriculum \
  --evaluations artifacts/eval-raw --output artifacts/curriculum-raw.json
```

Repeat for SFT using the identical corpus, probes and evaluation settings. Evaluation is a separate process, so it does not modify training RNG/optimizer state. It currently runs on a machine where checkpoints are available locally; the training Estimator does not automatically submit evaluation jobs. Evaluate all retained checkpoints after training, or copy complete checkpoints while a run continues.

Every checkpoint is evaluated on the same 128 held-out source prefixes in all three corpus renderings (raw, SFT-low and SFT-high for the new comparison), reporting per-source/token-weighted NLL and perplexity. These are different text distributions: compare models **within** each evaluation rendering, not raw NLL numerically against SFT NLL as a measure of superiority. Full-sequence SFT loss is not answer-only conditional loss. Long validation streams are evaluated only through their first context-length prefix; this is explicitly a bounded diagnostic.

The included probe generator creates seven small ICL diagnostic families: copy, first/last digit, reverse, sort, addition and parity. Four fixed demonstrations/family are in context; test inputs are disjoint from those demonstrations. They are **not** the published ElementalTask suite, certified novel skills, or a downstream SFT test. Natural pretraining may contain these operations. Freeze the generated JSONL and reuse its SHA-256 across all checkpoints/arms. The evaluator accepts custom JSONL probes with `id`, `family`, `prompt` and `answers` fields. Inputs exceeding the declared training context fail instead of truncating silently.

Greedy generation is scored by the first nonempty output line, with whitespace normalization. Probes opt into case-sensitive scoring using `case_sensitive: true`; the ElementalTask adaptation requires this for every task. Other probes default to case-insensitive scoring. Full-response exact match and empty-output counts are also reported, and raw predictions are retained for format-error inspection. Curriculum summaries show complete per-family curves and first sustained attainment at 50%, 80%, 90%. The primary criterion is 80% at two consecutive evaluated checkpoints. Acquisition before the first observed checkpoint is left-censored; unconfirmed/unattained thresholds remain right-censored. Observed intervals depend on evaluation cadence and do not establish a causal dependency between skills.

The research brief's **future-learning** experiment still requires frozen downstream SFT datasets/branches, unfamiliar task families or fictional facts, development-only LR selection, retention probes, and generic format-adaptation controls. This implementation supplies initial pretraining and checkpoint diagnostics, not those unrun transfer experiments. At 135M, inspect floor effects before allocating three seeds or claiming a curriculum difference.


### ElementalTask / Implicit Curriculum Hypothesis adaptation

The separate curriculum evaluation uses [ElementalTask](https://github.com/KaiserWhoLearns/ElementalTask), inspected at [revision 82a0d57](https://github.com/KaiserWhoLearns/ElementalTask/tree/82a0d57e2e2b41b34fdb2e5e58609b306f64e79b), as the protocol reference. The fresh-instance generator supplies five atomic operations (uppercase, lowercase, reverse, first letter, last letter) and eight explicit two-operation compositions from its string task design. Each appears as plain and character-spaced input/output, giving 26 families and 3,328 test prompts at 128/family. Five fixed, disjoint demonstrations use the upstream arrow format without an extra natural-language instruction. The same underlying examples are paired between spacing variants; examples/demonstrations are disjoint across operation families.

This is a **string-task subset adaptation**, not the full 53-atomic/38-composite paper evaluation. It does not import the upstream translation, morphology, factual lookup or TextFRCT data. The inspected current CSVs contain 12 simple and 40 composite categories, illustrating why revision pinning matters. Fresh mixed-case strings differ from the upstream released word/entity input pools; report this distribution change. The original seven numeric toy probes remain available through the separate probes module for smoke checks.

The inspected upstream simple/compositional scorers lowercase outputs. Here scoring preserves case to avoid treating unchanged lowercase text as successful uppercase conversion. The adapter also retains full first-line answers rather than dropping all but the first word. Spacing is scored as declared in the frozen probe, after whitespace normalization. These differences must be reported rather than describing the scores as an exact reproduction.

Use the atomic and composite curves to ask whether SFT changes their acquisition times/order and whether spacing changes the pattern. Do not infer internal prerequisite structure from the operation graph: for example, reverse-then-first is extensionally the same function as last-letter. Cases in which the 135M model remains at floor are censored observations, not negative skill dependencies. Future supervised-transfer experiments need independent datasets and interventions beyond these ICL measurements.

## Resource planning and validation

Approximate dense training compute is `6ND = 2.17e18 FLOPs` at the nominal raw target, with SFT compute proportional to each variant's actual tokens, excluding attention overhead, evaluation and data preparation. No GPU-hour estimate is claimed until measuring throughput on the selected hardware. With FP32 weights and Adam moments, 23 retained checkpoints are roughly 36–38 GB per arm before upload/archive overhead. Provision storage for the fully replicated corpus, checkpoint set, staging and caches. SQLite staging is not needed in the training input prefix.

The test suite uses a small local Llama and synthetic paired parquet, without downloading pretrained weights. It covers missing/noncontiguous source rows, exact deduplication, corpus corruption, matching source schedules, shifted labels, partial budgets, paired initialization, exact single-process resume, two-process gradient normalization and final partial batches, checkpoint evaluation, acquisition censoring, and notebook/launch syntax. The 135M parameter count is verified separately on a meta-device model.

The common recipe is intentionally provisional. The single-node CPT smoke test passed on p5en with BF16, DeepSpeed, evaluation and model export. Multi-node networking and full-budget training remain untested. Package lower/upper bounds are compatibility ranges, not a full environment lock; preserve the chosen image digest and recorded runtime versions for each experiment.

## Relationship to the existing repositories

The sole training implementation copies Nova’s run_cpt_job.ipynb, bash entrypoint, cpt.py and training utilities, with additions for random initialization, paired data and curriculum checkpoints. Docker definitions are copied from Nova into docker/training and docker/inference. All experiment code lives in instruction-pretraining. The unrelated text-only exporter was removed during consolidation; new data uses the matched JSONL pipeline.
