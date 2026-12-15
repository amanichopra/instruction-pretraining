# Training with Nova’s CPT workflow

Open [run_cpt_job.ipynb](../training/run_cpt_job.ipynb). Its AWS setup, global settings, hyperparameters, Jinja YAML generation and direct SageMaker PyTorch Estimator follow the Nova notebook. It defaults to full mode, Studio role credentials and one p5en.48xlarge per arm using the west-region training plan. Set LOCAL_CORPUS_DIR to the completed ChatML output. Executing the launch cell submits three full comparison jobs; the separate status cell monitors them without resubmitting.

The upload cell verifies and sends only manifest-listed files to s3://training-nova-models-us-west-2/instruction-pretraining/corpora/<fingerprint>/, publishing manifest.json last. All arms share this URI with FullyReplicated input. Upload raw.bin, sft_low.bin, sft_high.bin, sources.jsonl, tokenizer/, architecture/ and manifest.json; omit staging.sqlite, parts/, conversion-state.json, locks and audit reports. The SDK uploads the training scripts separately when submitting jobs. If the corpus is already uploaded, set CORPUS_S3_URI and skip the upload cell. Review the remote-manifest validation cell's token totals, steps and instance counts before executing the launch cell.

## Files to read

| File under training/ | Purpose |
| --- | --- |
| run_cpt_job.ipynb | Configure and launch the comparison arms |
| training_scripts/accelerate_sagemaker_train.sh | Copied Nova Accelerate/DeepSpeed entrypoint |
| training_scripts/cpt.py | Copied Nova model/data setup and HF Trainer |
| training_scripts/recipes/ | Raw/SFT smoke/full YAML settings |
| training_scripts/paired_pretraining.py | Matched source dataset, token accounting and checkpoint metadata |
| training_scripts/training_utilities.py | Copied Nova logging, model staging and Trainer utilities |

The SageMaker SDK bundles the existing instruction_pretraining package alongside the training scripts so the paired data reader is shared. No Nova runtime import is required.

## What changed in cpt.py

initialize_from_scratch=true calls AutoModelForCausalLM.from_config with a fixed seed. Only the architecture and tokenizer are loaded, with no pretrained weights. The ordinary JSONL → tokenize → pack_dataset CPT path is retained.

paired_corpus_path selects the prepared corpus instead of JSONL tokenization. Full recipes use paired_sampling=single_pass and paired_arm=raw, sft_low or sft_high. The three arms share source documents. The original plain-format subsets satisfied the per-document ±10% bounds; converting those same pairs to ChatML can cross the bounds. The launcher accepts both manifest formats and reports the conversion's new totals and ratio violations. Each arm reads all its selected text once, with no repetition or token truncation. token_budget=0 derives each arm's actual total and max_steps=-1 derives its optimizer steps. The saved corpus tokenizer is loaded directly and no second chat template is applied. Smoke recipes retain the older source_balanced sampler. HF Trainer still owns optimization, accumulation, distributed execution, evaluation and resume.

The checkpoint callback requests native Trainer saves at 0%, 1%, 2%, 5%, then every 5%. It adds source-exposure metadata for the existing evaluator. Native HF checkpoints include optimizer/scheduler/RNG state; historical custom-loop checkpoints can be evaluated but cannot resume this Trainer workflow.

The copied bash script only changes total-GPU recomputation after the command-line override. Utility changes allow config-only downloads and defer sequence-parallel imports when SP is unused. This experiment uses sp_size=1 and ZeRO stage 2.

## Attention and data size

The recipe selects PyTorch SDPA. CUDA can dispatch SDPA to a FlashAttention kernel when compatible; the selected backend is not guaranteed by the recipe. HF Trainer supports the same attention implementations as a direct PyTorch loop. There is no need to replace Trainer to use fast attention.

RUN_MODE="full" selects one pass per arm and rejects the old smoke corpus. The upload cell sets CORPUS_S3_URI to the fingerprint-specific prefix of your completed local corpus. For new data use the [local build command](data_preparation.md); the direct builder produces JSONLs for run_pretrain_job.ipynb. This historical binary launcher remains for existing binary corpora, not the new direct output. The raw target includes the complete last document, recording a small overshoot. SFT-low/high token totals differ from raw and are reported in the manifest. No full corpus or full research run has been produced locally.

## Local verification

Install the training dependencies with pip install -e ".[training,test]". Local checks use a tiny random Llama, with CPU execution and a two-process Gloo check. Run:

    PYTHONPATH=src:training/training_scripts:tests pytest tests/test_cpt_workflow.py -q

The local CPU test stack is Transformers 5.6.2, Accelerate 1.13.0 and TRL 0.29.0. The CPT path relies on explicit shift_labels support and Trainer’s global token denominator. Keep the training image compatible with these versions; the SageMaker image also supplies DeepSpeed and its MLflow integration.

The one-node SageMaker CPT smoke job nova-training-smollm2-cpt-raw-smoke-20261105-1550 completed successfully: 64 steps, 8,388,608 tokens, evaluation, MLflow logging and model export. Trainer reported 57.72 seconds; SageMaker reported 204 seconds including setup/upload after the capacity wait. It used the existing Nova image digest sha256:a825775be65aa6b4a69ff6427ae45ae8a3aea93b41ffb7179a263fba2bdd34b6. Multi-node execution and full-budget research runs remain untested.

Image definitions now live in [docker/](../docker/README.md). The previous custom-loop trainer, notebook and launcher were removed. Existing data, checkpoints and launch receipts remain under artifacts/.
