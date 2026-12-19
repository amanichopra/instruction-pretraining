# Instruction pretraining

Build matched **raw** and **SFT-low** JSONL datasets locally:

~~~bash
python -m pip install -e '.[data]'
build-corpus --output /path/to/large-disk/corpus-50b --workers 8 --tokenizer-threads 2
~~~

Defaults: 50 billion raw training tokens, 2,000 candidate shards, the pinned
SmolLM2 tokenizer, and the existing ChatML format. Rerun the same command to
resume; worker/thread counts can change on resume. The example uses eight
processes with two tokenizer threads each. Final JSONLs and manifest are directly in corpus-50b/. The builder uses no SQLite or token binaries. Add --s3-output s3://bucket/new-prefix to upload each completed shard and remove its local JSONLs.
See [Data preparation](docs/data_preparation.md) for storage, settings, and
storage-limited S3 output. This is the only data-preparation pipeline; the old
SQLite builder, converter and exporter have been removed.

| Directory | Contents |
| --- | --- |
| src/instruction_pretraining/ | Dataset pipeline and corpus analysis |
| training/ | Training/evaluation notebooks and Nova training scripts |
| scripts/ | Evaluation, job management, and data-viewing utilities |
| docker/ | Training and inference images |
| tests/ | Dataset and training checks |
| artifacts/ | Local datasets, receipts, and results (gitignored) |

Train with [run_pretrain_job.ipynb](training/run_pretrain_job.ipynb) and
[pretrain.py](training/training_scripts/pretrain.py); see the
[JSONL training guide](docs/jsonl_pretraining.md).
Binary-corpus training and research tools remain for earlier experiments.

Run make help for image, test, and analysis commands. Historical experiment
notes are in [docs/smollm2_experiment.md](docs/smollm2_experiment.md).

## Experiments

| # | experiment | status | summary |
|---|---|---|---|
| 01 | [FineInstructions replication](experiments/01_fineinstructions_replication/) | complete (2026-11-20) | 135M Llama from scratch on 1B tokens per arm, 1× RTX 3090, evaluated with the paper's protocol on external benchmarks. Instruction-format pretraining beats raw-document pretraining on MixEval, MT-Bench-101 and AlpacaEval (59.1% LC win rate). Re-judged with gpt-5.4-mini (the paper's gpt-5-mini is retired): MixEval Std +9.6 pts. |
| 02 | [Learning trajectories](experiments/02_learning_trajectories/) | complete (2026-12-07) | Re-trains experiment 01's arms with 40 snapshots each (135M × 2 seeds, 480M × 1) and scores every snapshot on the Implicit Curriculum Hypothesis task suite (Liu et al. 2026). Same order of skill acquisition (ρ gap ≈ seed noise), but raw text learns 1.1–1.3× sooner and ends ahead on 61–68 of 81 tasks. |
| 03 | [FineInstructions benchmarks on the 50B-token models](experiments/03_fineinstructions_benchmarks_aman_models/) | complete (2026-12-16) | raw_135m vs sft_low_135m with the paper's protocol: MixEval Std +11.2, Hard +9.0, MT-Bench-101 +0.26, AlpacaEval LC 54.1%. |
| 04 | [Exact-scored benchmark suite](experiments/04_benchmark_suite/) | complete (2026-12-17) | 35 rows over 12 benchmarks (log-likelihood, generative MC, BLiMP) on experiment 01's arms: a near-tie (IPT-9 mean 39.1 / 39.2 / 39.6); SFT's BoolQ lead (+11.4) is a bias toward answering "yes" (no arm beats always-yes, 62.2%); raw wins BLiMP, ARC-Easy, CSQA. Chinchilla-scale retrain + RL code included, not run. |

Each experiment directory is self-contained: code, scripts, a README with the setup and findings,
and the result files. Data and model checkpoints are not committed.

The paper built from these experiments is in [paper/](paper/) (ICML 2027 format; `make_figures.py`
regenerates the figures).
