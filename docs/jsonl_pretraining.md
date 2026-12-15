# JSONL pretraining with Nova's Trainer

Build data locally with build-corpus; see [Data preparation](data_preparation.md).
The direct builder writes raw/SFT-low JSONLs and the manifest at its output root.
With --s3-output, use that completed S3 prefix and skip local upload.
The direct builder is the only supported data-preparation pipeline.

Open [run_pretrain_job.ipynb](../training/run_pretrain_job.ipynb) to upload and
train. Set JSONL_DIR, clear the previous JSONL_S3_URI before uploading, set
RAW_TARGET to the corpus budget (50_000_000_000 by default), and regenerate
recipes. The launcher accepts two- or three-arm exports and derives validation
channels from the manifest. Increase training disk space for larger corpora.

The entry point is training/training_scripts/pretrain.py, derived from Nova's
Trainer workflow. It uses the ordinary JSONL loader, Accelerate/DeepSpeed,
MLflow and native Trainer checkpoints. No paired-corpus adapter is required.

Each record has source_id, text and token_count. All selected pairs for a
source are in its SFT text. Newlines are JSON-escaped; each record occupies one
physical line. Keep train/validation directories separate. Use the exported
tokenizer and do not apply the chat template a second time.

## Training controls

The entry point accepts these generic flags in its YAML recipe:

    initialize_from_scratch: true
    add_bos_token: false
    add_eos_token: false
    validate_token_counts: true
    expected_train_tokens: 0  # notebook fills the actual total for each arm
    expected_parameters: 134515008
    packing_strategy: wrapped
    padding_free: false
    attn_implementation: flash_attention_4
    num_train_epochs: 1
    max_steps: -1
    seed: 42
    data_seed: 1729

Random initialization uses AutoConfig and AutoModelForCausalLM.from_config,
resetting the seed immediately before construction. Metadata staging fetches no
weights; the provided launcher loads the exported assets locally. Setting
initialize_from_scratch=false retains Nova's pretrained-weight loading path.

BOS/EOS insertion defaults to true for ordinary Nova JSONL inputs. The supplied
recipes explicitly disable both because exported text already has its intended
boundaries. The trainer checks each row's token count and its arm's total, and
rejects packing that changes the count. Wrapped packing preserves long-document
tails; truncating BFD is unsuitable here.

All text receives standard causal-LM loss, including prompts and formatting.
Do not enable assistant-only loss or apply another chat template. Use the
exported tokenizer rather than a separately modified tokenizer.

These are ordinary one-epoch Trainer runs. Input-token totals are preserved,
but standard loss shifting and distributed final-batch handling are not the old
paired adapter's exact loss-target accounting. Standard checkpoint/evaluation
settings replace that adapter's curriculum callback. The provided launcher saves
checkpoints every 500 optimizer steps (latest three retained), evaluates all
available validation renderings every 1,000 steps and at training end, and exports
the final model separately. Metrics log to MLflow every 10 optimizer steps.

The selected configuration uses BF16 and requires FlashAttention 4, checked and
logged at startup. Wrapped packing retains all tokens in 2,048-token sequences.
Two nodes with eight GPUs each, eight sequences per GPU, and one accumulation
step yield 262,144 input tokens per optimizer step. Activation checkpointing is
disabled for this small model.

The WSD scheduler warms up over 2% of optimizer steps to 6e-4, remains stable
for 78%, then cosine-decays over the final 20% to 6e-5. Transformers' WSD also
starts warmup at this minimum LR. The recipe uses warmup_steps=0.02, the newer
API's fractional form; it does not use the removed warmup_ratio argument.
PretrainingTrainer converts the recipe's
decay_ratio=0.2 into num_decay_steps using Trainer's actual optimizer-step
count, including distributed batching. The two arms retain their own one-epoch
step totals.

## SageMaker / your existing Nova notebook

The supplied run_pretrain_job.ipynb uses the configured Nova account, image,
role and training plan. It uploads manifest-listed JSONLs/assets and generates
one recipe per selected arm. The Launch cell is configured for two jobs, raw
and sft_low, each with
two p5en.48xlarge instances / 16 GPUs per job. Nothing is submitted until that
cell runs. The existing training plan queues jobs when capacity is unavailable;
the pending timeout is 24 hours. MLflow uses the user-selected app ARN
arn:aws:sagemaker:us-west-2:530615869953:mlflow-app/app-KS4KD6VGKHQ6.

| Channel | S3 suffix under the export prefix | Container path |
| --- | --- | --- |
| train | ARM/train | /opt/ml/input/data/train |
| assets | assets | /opt/ml/input/data/assets |
| eval_raw | raw/validation | /opt/ml/input/data/eval_raw |
| eval_sft_low | sft_low/validation | /opt/ml/input/data/eval_sft_low |
| eval_sft_high | sft_high/validation | /opt/ml/input/data/eval_sft_high |

Use FullyReplicated distribution. Point model_name_or_path to
/opt/ml/input/data/assets/architecture and tokenizer_name_or_path to
/opt/ml/input/data/assets/tokenizer. Set eval_dataset_paths to the JSON mapping
of evaluation names to those paths. Keep train/validation directories separate:
Nova's loader consumes all *.jsonl in a directory.

To use your original Nova notebook, copy pretrain.py beside its existing
training_utilities.py, select script=pretrain.py in Estimator hyperparameters,
include the controls above in the generated YAML, and map the JSONL/assets
channels as shown. Setting Python variables without adding them to the YAML
template does not pass them to the script.

The trainer uses only Nova's ordinary utility/entrypoint files. Neither
paired_pretraining.py nor the instruction_pretraining package is required inside
the training job. The package is only used on the preparation/launch machine.
