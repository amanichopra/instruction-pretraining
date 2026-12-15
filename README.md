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
