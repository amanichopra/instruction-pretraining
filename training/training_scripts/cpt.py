from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone
from distutils.util import strtobool
import json
import mlflow
import os
import time
import torch
from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForCausalLM,
    AutoConfig,
    AutoTokenizer,
    set_seed,
    TrainingArguments
)
from transformers.trainer_utils import get_last_checkpoint
from trl import TrlParser, ModelConfig, pack_dataset
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
from datasets import Dataset
from training_utilities import (
    configure_logging,
    is_model_path_dir,
    get_model_save_dir,
    is_main_process,
    log_mlflow_params_if_main_process,
    log_mlflow_metrics_if_main_process,
    export_hf_token_from_secret,
    load_jsonl_dataset_from_dir,
    PerplexityCallback,
    prepare_sagemaker_model_dir,
    stage_model_locally_if_needed,
    SPAwareTrainer
)

import shutil
from paired_pretraining import (
    prepare_paired_data, PairedSamplerMixin, CurriculumCheckpointCallback,
)

class PairedCPTTrainer(PairedSamplerMixin, SPAwareTrainer):
    """Nova's Trainer with deterministic paired-data ordering and token reporting."""
    def log(self, logs, start_time=None):
        logs = dict(logs)
        logs["processed_training_tokens"] = min(
            self.state.global_step * self.train_dataset.batch_tokens, self.train_dataset.budget
        )
        return super().log(logs, start_time)

@dataclass
class ScriptArguments:
    train_dataset_path: str  # Path to training data.
    sp_size: int
    dp_size: int
    eval_dataset_paths: str = ( # TODO: make this required.
        None  # JSON string of {"name": "path", ...} for eval datasets.
    )
    test_dataset_paths: str = (
        None  # JSON string of {"name": "path", ...} for holdout test sets.
    )
    packing_strategy: str = "bfd"  # Either "bfd", "bfd_split", or "wrapped".
    dataset_text_field: str = "text"  # Field containing the text for CPT.
    tokenizer_name_or_path: str = None
    max_seq_length: int = 4096
    aws_secret_manager_region: str = None
    aws_secret_manager_secret_name: str = None
    aws_secret_manager_key_name: str = None
    job_id: str = None
    nccl_timeout: str = ""
    initialize_from_scratch: bool = False
    paired_corpus_path: str = None
    paired_arm: str = "raw"
    paired_sampling: str = "source_balanced"
    token_budget: int = 0
    expected_parameters: int = 0
    tokens_per_parameter: int = 0  # Full runs enforce this against the actual model.
    max_eval_sources: int = 128
    padding_free: bool = True
    dataset_num_proc: int = 64  # Upper bound on tokenization workers; capped by os.cpu_count().


logger = configure_logging(__name__)


def resolve_mlflow_run_name(script_args: ScriptArguments) -> str | None:
    return script_args.job_id


def log_disk_usage(path="/tmp"):
    total, used, free = shutil.disk_usage(path)
    logger.info(f"[Disk usage for {path}]")
    logger.info(f"Total: {total / 1e9:.2f} GB")
    logger.info(f"Used:  {used / 1e9:.2f} GB")
    logger.info(f"Free:  {free / 1e9:.2f} GB")


def resolve_num_workers(dataset_num_proc):
    num_workers = min(os.cpu_count() or 1, dataset_num_proc)
    if num_workers < 1:
        raise ValueError("dataset_num_proc must be positive")
    # datasets forks a subprocess even for num_proc=1, which is slower than
    # tokenizing in-process; None keeps it single-process.
    return None if num_workers == 1 else num_workers


def batched_tokenize(examples, tokenizer):
    # Single batched call dispatches into the Rust fast tokenizer instead of
    # paying per-document Python->Rust overhead for every example.
    input_ids = tokenizer(examples["text"], add_special_tokens=False,
                          truncation=False, padding=False)["input_ids"]
    for tokens in input_ids:
        if tokenizer.bos_token_id is not None and (
            not tokens or tokens[0] != tokenizer.bos_token_id
        ):
            tokens.insert(0, tokenizer.bos_token_id)
        tokens.append(tokenizer.eos_token_id)
    return {
        "input_ids": input_ids,
    }


def train_function(
    model_args: ModelConfig,
    script_args: ScriptArguments,
    training_args: TrainingArguments,
):
    """Main training function for continued pre-training."""

    logger.info(f"Model parameters: {model_args}")
    logger.info(f"Script parameters: {script_args}")
    logger.info(f"Training parameters: {training_args}")

    # Experiment mode uses the existing paired corpus; normal CPT keeps the
    # original JSONL -> tokenize -> pack_dataset path below.
    paired = script_args.paired_corpus_path is not None
    tokenized_evals, eval_dataset_stats, total_eval_tokens = {}, {}, 0
    if paired:
        corpus, tokenized_train, tokenized_evals, data_collator = prepare_paired_data(script_args, training_args)
        if (model_args.model_name_or_path, model_args.model_revision) != (corpus.manifest["model"], corpus.manifest["model_revision"]):
            raise ValueError("Model/tokenizer identity differs from the paired corpus")
        if not script_args.initialize_from_scratch:
            raise ValueError("The paired experiment requires initialize_from_scratch=true")
        model_load_path = str(Path(script_args.paired_corpus_path) / "architecture")
        tokenizer_load_path = str(Path(script_args.paired_corpus_path) / "tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_load_path, local_files_only=True)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        num_workers = resolve_num_workers(script_args.dataset_num_proc)
    else:
        # Load pre-split train/eval datasets.
        logger.info("Loading pre-split train/eval datasets...")

        train_dataset = load_jsonl_dataset_from_dir(
            script_args.train_dataset_path, "train", logger
        )
        logger.warning(f"Sample from training dataset: {train_dataset[0]}. Rank {training_args.process_index}")

        # Load paths containing eval datasets.
        if script_args.eval_dataset_paths or paired:
            eval_paths = json.loads(script_args.eval_dataset_paths)

            eval_datasets = {}
            for name, path in eval_paths.items():
                logger.info(f"Loading '{name}' from {path}...")
                eval_dataset = load_jsonl_dataset_from_dir(path, name, logger)
                eval_datasets[name] = eval_dataset
                logger.info(f"Sample from eval dataset '{name}': {eval_dataset[0]}")

        # Extracting model.tar.gz if exists.
        prepare_sagemaker_model_dir(logger)

        model_load_path = stage_model_locally_if_needed(
            model_args.model_name_or_path, model_args.model_revision, logger, config_only=script_args.initialize_from_scratch
        )
        if script_args.tokenizer_name_or_path:
            tokenizer_load_path = stage_model_locally_if_needed(
                script_args.tokenizer_name_or_path, model_args.model_revision, logger, config_only=True
            )
        else:
            tokenizer_load_path = model_load_path

        # Load tokenizer.
        logger.info(f"Loading tokenizer from {tokenizer_load_path}...")

        # Load tokenizer.
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_load_path,
            revision=model_args.model_revision,
            local_files_only=True,
        )
        # tokenizer.eos_token = '<|endoftext|>' # TODO: parametrize
        if (
            tokenizer.pad_token is None
        ):  # Specific fix for Llama models: https://discuss.huggingface.co/t/how-to-set-the-pad-token-for-meta-llama-llama-3-models/103418/2
            tokenizer.pad_token = tokenizer.eos_token
            logger.info(
                f"Setting pad_token to eos_token: {tokenizer.eos_token}. Be mindful that this could cause unexpected behavior."
            )

        # Process all training documents at once (not batched) to ensure proper concatenation.
        logger.info(
            f"Packing training dataset using {script_args.packing_strategy} strategy with max_seq_length={script_args.max_seq_length}."
        )

        # all_train_texts = train_dataset[script_args.dataset_text_field]
        # if script_args.packing_strategy == "document_aware":
        #     train_result = document_aware_packing(
        #         {script_args.dataset_text_field: all_train_texts},
        #         tokenizer,
        #         script_args.dataset_text_field,
        #         script_args.max_seq_length,
        #     )
        # elif script_args.packing_strategy == "fixed_size":
        #     train_result = fixed_size_packing(
        #         {script_args.dataset_text_field: all_train_texts},
        #         tokenizer,
        #         script_args.dataset_text_field,
        #         script_args.max_seq_length,
        #     )
        # tokenized_train = Dataset.from_dict(train_result)

        # Determine how many CPU cores to use for tokenization (for example, SageMaker ml.p5en.48xlarge has 192).
        num_workers = resolve_num_workers(script_args.dataset_num_proc)
        log_disk_usage("/tmp")

        # Each host has its own cache. Tokenize once on local rank 0 and let the
        # other GPU ranks hit the warm datasets cache instead of re-tokenizing.
        with training_args.main_process_first(local=True, desc="training tokenization and packing"):
            tokenized_train = train_dataset.map(
                batched_tokenize,
                batched=True,
                fn_kwargs={
                    "tokenizer": tokenizer,
                },
                remove_columns=train_dataset.column_names, # Crucial: drops the raw 'text' column
                num_proc=num_workers,
                desc="Tokenizing training data"
            )

            tokenized_train = pack_dataset(tokenized_train, script_args.max_seq_length, script_args.packing_strategy)

        # The above function is expensive and can cause timeout errors if ranks lose synchronization, so we call it after packing to ensure all ranks are synchronized before moving on to the next step.
        training_args.distributed_state.wait_for_everyone()

        logger.info(f"Training dataset tokenized: {len(tokenized_train)} samples.")

        # Tokenize eval dataset(s).
        if script_args.eval_dataset_paths or paired:
            logger.info(
                f"Packing eval dataset using {script_args.packing_strategy} strategy with max_seq_length={script_args.max_seq_length}."
            )
            tokenized_evals = {}
            for name, dataset in eval_datasets.items():
                logger.info(f"Processing eval dataset: {name}.")
                with training_args.main_process_first(local=True, desc=f"{name} tokenization and packing"):
                    tokenized_eval = dataset.map(
                        batched_tokenize,
                        batched=True,
                        fn_kwargs={
                            "tokenizer": tokenizer,
                        },
                        remove_columns=dataset.column_names, # Crucial: drops the raw 'text' column
                        num_proc=num_workers,
                        desc="Tokenizing eval data"
                    )

                    tokenized_evals[name] = pack_dataset(tokenized_eval, script_args.max_seq_length, script_args.packing_strategy)
                logger.info(
                    f"Eval dataset '{name}' tokenized: {len(tokenized_evals[name])} samples."
                )

    # Calculate total train tokens after packing.
    total_train_tokens_tensor = torch.zeros(1, dtype=torch.long).to(training_args.device)
    if is_main_process(): # Only compute on main rank.
        total_train_tokens = script_args.token_budget if paired else sum(len(sample["input_ids"]) for sample in tokenized_train)
        total_train_tokens_tensor[0] = total_train_tokens
        logger.info(f"Main process calculated {total_train_tokens} tokens.")
    if torch.distributed.is_initialized():
        torch.distributed.broadcast(total_train_tokens_tensor, src=0) # Broadcast to all ranks.
    total_train_tokens = total_train_tokens_tensor.item()
    training_args.distributed_state.wait_for_everyone() # Sync all ranks before and reset NCLL clock before moving on.


    avg_train_seq_length = (
        total_train_tokens / len(tokenized_train) if len(tokenized_train) > 0 else 0
    )  # This should be max_seq_length for fixed_size_packing, but may be lower for document_aware_packing.

    # Calculate total eval tokens after packing.
    if script_args.eval_dataset_paths or paired:  # Only calculate on main process.
        total_eval_tokens = 0
        eval_dataset_stats = {}
        for name, dataset in tokenized_evals.items():
            eval_tokens = sum(sum(label != -100 for label in sample["labels"]) if paired else len(sample["input_ids"]) for sample in dataset)
            total_eval_tokens += eval_tokens
            avg_eval_seq_len = (
                eval_tokens / len(dataset) if len(dataset) > 0 else 0
            )  # This should be max_seq_length for fixed_size_packing, but may be lower for document_aware_packing.
            eval_dataset_stats[name] = {
                "sequences": len(dataset),
                "tokens": eval_tokens,
                "avg_seq_length": avg_eval_seq_len,
            }
        total_tokens = total_train_tokens + total_eval_tokens
    else:
        total_tokens = total_train_tokens

    # Load pretrained model.
    logger.info(f"Loading model: {model_load_path}...")

    # Define model kwargs.
    model_kwargs = dict(
        attn_implementation=model_args.attn_implementation,
        dtype=model_args.dtype
        if model_args.dtype in ["auto", None]
        else getattr(torch, model_args.dtype),
        # use_cache=False if training_args.gradient_checkpointing else True,
        low_cpu_mem_usage=True
        if not strtobool(os.environ.get("ACCELERATE_USE_DEEPSPEED", "false"))
        else None,
    )

    # Check if model model is a checkpoint.
    if script_args.initialize_from_scratch:
        logger.info("Initializing a new model from architecture configuration.")
    elif is_model_path_dir(model_args.model_name_or_path):
        logger.info(f"Training model from previous finetune: {model_args.model_name_or_path}.")
    else:
        logger.info(f"Training model from base from HF: {model_args.model_name_or_path}.")
        logger.info(f"Using staged local model directory: {model_load_path}.")

    # Under DeepSpeed ZeRO-3, all ranks must enter the same model init path.
    if script_args.initialize_from_scratch:
        # Config and tokenizer only: do not load any pretrained weight file.
        config = AutoConfig.from_pretrained(model_load_path, local_files_only=True)
        set_seed(training_args.seed)
        model = AutoModelForCausalLM.from_config(
            config, attn_implementation=model_args.attn_implementation,
            dtype=model_kwargs["dtype"],
        )
        logger.info("Random initialization from model config (no pretrained weights).")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_load_path, local_files_only=True, **model_kwargs
        )
    training_args.distributed_state.wait_for_everyone()

    if not paired:
        data_collator = DataCollatorForLanguageModeling(
            pad_token_id=tokenizer.pad_token_id,
            padding_free=script_args.padding_free,  # true requires FlashAttention
            pad_to_multiple_of=script_args.sp_size if script_args.sp_size > 1 else None # this is only needed if SP is enabled since the # of tokens in a sequence MUST be divisible by sp_size.

        )
    # data_collator = DataCollatorWithFlattening()  # TODO: Test this collator.

    # Calculate total and trainable parameters.
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if total_params > 0:
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")
        logger.info(
            f"Percentage trainable: {100 * trainable_params / total_params:.2f}%"
        )
    else:
        logger.info(
            "Note: Parameter count is 0, likely due to DeepSpeed Zero3 sharding."
        )

    # Same HF Trainer execution path as Nova; the callback only controls saves.
    callbacks = [PerplexityCallback()]
    curriculum = None
    if paired:
        curriculum = CurriculumCheckpointCallback(tokenized_train, model, model_args, script_args, training_args)
        callbacks.append(curriculum)
    trainer_class = PairedCPTTrainer if paired else SPAwareTrainer
    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_evals,
        data_collator=data_collator,
        processing_class=tokenizer,
        callbacks=callbacks,
    )

    if curriculum:
        curriculum.trainer = trainer

    # Log dataset statistics to MLflow.
    # Prepare dataset metrics.
    dataset_metrics = {
        "num_train_tokens": total_train_tokens,
        "num_train_sequences": len(tokenized_train),
        "train_avg_seq_length": avg_train_seq_length,
        "train_seq_utilization_pct": 100
        * avg_train_seq_length
        / script_args.max_seq_length,
    }

    # Add eval dataset(s) metrics.
    total_eval_sequences = sum(len(ds) for ds in tokenized_evals.values())
    dataset_metrics["num_eval_sequences_total"] = total_eval_sequences
    dataset_metrics["num_eval_tokens"] = total_eval_tokens

    for name, stats in eval_dataset_stats.items():
        dataset_metrics[f"num_eval_sequences_{name}"] = stats["sequences"]
        dataset_metrics[f"num_eval_tokens_{name}"] = stats["tokens"]
        dataset_metrics[f"eval_avg_seq_length_{name}"] = stats["avg_seq_length"]
        dataset_metrics[f"eval_seq_utilization_pct_{name}"] = (
            100 * stats["avg_seq_length"] / script_args.max_seq_length
        )

    # Note: test_tokens and total_tokens will be added after the holdout test set is loaded.
    logger.info(f"Dataset statistics prepared for MLflow: {dataset_metrics}.")

    # SageMaker input checkpoint channel or the automatically synchronized output.
    checkpoint_root = '/opt/ml/input/data/chkpt' if os.path.isdir('/opt/ml/input/data/chkpt') else training_args.output_dir
    last_checkpoint = get_last_checkpoint(checkpoint_root) if os.path.isdir(checkpoint_root) else None
    if curriculum and last_checkpoint:
        if not (Path(last_checkpoint) / "complete.json").exists():
            raise ValueError("Latest paired checkpoint is incomplete; inspect before resuming")
        curriculum.validate_resume(last_checkpoint)
    logger.info(f"Resume checkpoint: {last_checkpoint}")
    # Training loop.
    training_args.distributed_state.wait_for_everyone() # Synchronize all ranks before training to reset the NCCL clock.
    logger.info(f'Starting training {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} for {training_args.num_train_epochs} epochs.')
    logger.warning(f"Process {training_args.process_index} is ready to train on {os.environ.get('SM_CURRENT_HOST')}. Ensure that all ranks are being used.") # Log on all ranks to ensure .train() will be called on all ranks.
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    # Log metrics.
    if is_main_process():
        metrics = train_result.metrics
        metrics["num_train_sequences"] = len(tokenized_train)
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()
        logger.info(f"Training completed. Final metrics: {metrics}")

    # Log dataset statistics to MLflow (main process only, while the run is active).
    # If a holdout test set is configured, log complete stats after test evaluation.
    # Otherwise, log now with the available stats.
    if not script_args.test_dataset_paths:
        # No holdout test set: log train and eval stats now.
        dataset_metrics["test_tokens"] = 0  # No holdout test set.
        dataset_metrics["total_tokens"] = total_tokens
        log_mlflow_params_if_main_process(dataset_metrics)
        logger.info(f"Logged dataset statistics to MLflow: {dataset_metrics}.")

    else:
        # Holdout test set evaluation.
        logger.info("Holdout test set evaluation:")
        test_paths = json.loads(script_args.test_dataset_paths)
        logger.info(f"Loading {len(test_paths)} test datasets:")

        test_datasets = {}
        for name, path in test_paths.items():
            logger.info(f"Loading '{name}' from {path}...")
            dataset = load_jsonl_dataset_from_dir(path, name, logger)
            test_datasets[name] = dataset
            logger.info(f"Loaded {len(dataset)} documents from '{name}'.")

        # Tokenize test datasets and calculate token counts.
        tokenized_test_sets = {}
        holdout_test_stats = {}
        total_holdout_test_tokens = 0

        for name, dataset in test_datasets.items():
            logger.info(f"Processing test dataset: {name}.")
            with training_args.main_process_first(local=True, desc=f"{name} test tokenization and packing"):
                tokenized_test = dataset.map(
                    batched_tokenize,
                    batched=True,
                    fn_kwargs={
                        "tokenizer": tokenizer,
                    },
                    remove_columns=dataset.column_names, # Crucial: drops the raw 'text' column
                    num_proc=num_workers,
                    desc="Tokenizing test data"
                )
                tokenized_test = pack_dataset(tokenized_test, script_args.max_seq_length, script_args.packing_strategy)
            tokenized_test_sets[name] = tokenized_test

            # Calculate tokens for this test set.
            test_tokens = sum(len(sample["input_ids"]) for sample in tokenized_test)
            total_holdout_test_tokens += test_tokens
            avg_seq_len = test_tokens / len(tokenized_test) if len(tokenized_test) > 0 else 0

            holdout_test_stats[name] = {
                "num_test_sequences": len(tokenized_test),
                "num_test_tokens": test_tokens,
                "test_avg_seq_length": avg_seq_len,
            }

            logger.info(f"{name}: {len(tokenized_test)} sequences, {test_tokens:,} tokens.")

        # Evaluate on each test set.
        test_results = {}
        for name, test_dataset in tokenized_test_sets.items():
            logger.info(f"Evaluating on {name} test set...")
            # Temporarily replace eval dataset.
            original_eval_dataset = trainer.eval_dataset
            trainer.eval_dataset = test_dataset

            test_metrics = trainer.evaluate()
            test_results[name] = test_metrics

            # Restore original eval dataset.
            trainer.eval_dataset = original_eval_dataset

            logger.info(f"Test results for {name}:")
            for key, value in test_metrics.items():
                logger.info(f"{key}: {value}")

            # Log to MLflow with a 'test_' prefix.
            mlflow_metrics = {
                f"test_{name}_{k}": v for k, v in test_metrics.items()
            }
            log_mlflow_metrics_if_main_process(mlflow_metrics)
            logger.info(f"Logged test metrics to MLflow for {name}.")

        # Update total_tokens to include holdout test tokens.
        total_tokens += total_holdout_test_tokens

        # Log holdout test token statistics to MLflow.
        # Add test_tokens and total_tokens to dataset_metrics.
        total_test_sequences = sum(len(ds) for ds in tokenized_test_sets.values())
        dataset_metrics["num_test_sequences"] = total_test_sequences
        dataset_metrics["num_test_tokens"] = total_holdout_test_tokens
        dataset_metrics["num_total_tokens"] = total_tokens

        # Add per-holdout-test-set token counts.
        for name, stats in holdout_test_stats.items():
            dataset_metrics[f"num_test_sequences_{name}"] = stats[
                "num_test_sequences"
            ]
            dataset_metrics[f"num_test_tokens_{name}"] = stats["num_test_tokens"]
            dataset_metrics[f"test_avg_seq_length_{name}"] = stats[
                "test_avg_seq_length"
            ]
            dataset_metrics[f"test_seq_utilization_pct_{name}"] = (
                100 * stats["test_avg_seq_length"] / script_args.max_seq_length
            )

        # Log updated params.
        log_mlflow_params_if_main_process(dataset_metrics)
        logger.info(
            f"Logged complete dataset statistics to MLflow including holdout test tokens: {dataset_metrics}"
        )

        logger.info("Holdout test set evaluation complete.")

    # Save model.
    logger.info("Saving model...")

    # Restore k/v cache for fast inference.
    trainer.model.config.use_cache = True

    # Save final model to SageMaker model output directory.
    model_save_dir = get_model_save_dir(model_args.model_name_or_path)

    training_args.distributed_state.wait_for_everyone()

    logger.info(f"Saving full model to {model_save_dir}.")
    trainer.save_model(model_save_dir)
    logger.info(f"Model saved to {model_save_dir}.")

    # Wait for all processes to finish saving.
    training_args.distributed_state.wait_for_everyone()

    # Save tokenizer.
    if is_main_process():
        tokenizer.save_pretrained(model_save_dir)  # only needed if main process
    logger.info(f"Tokenizer saved to {model_save_dir}.")

    # Save model card (main process only).
    if is_main_process():
        trainer.create_model_card(
            tags=["sagemaker", model_args.model_name_or_path, "CPT"]
        )
        logger.info("Model card created.")

    logger.info("CPT complete.")


def main():
    """Parse arguments and launch training."""
    parser = TrlParser((ModelConfig, ScriptArguments, TrainingArguments))
    model_args, script_args, training_args = parser.parse_args_and_config()

    export_hf_token_from_secret(script_args, logger)

    if script_args.sp_size > 1:
        from accelerate.utils import ParallelismConfig, DeepSpeedSequenceParallelConfig
        parallelism_config = ParallelismConfig(
            sp_backend="deepspeed",
            sp_size=script_args.sp_size,
            dp_shard_size=script_args.dp_size,
            sp_handler=DeepSpeedSequenceParallelConfig(
                sp_seq_length_is_variable=True,
                sp_attn_implementation=model_args.attn_implementation,
            ),
        )
        training_args.parallelism_config = parallelism_config

    if script_args.nccl_timeout:
        os.environ["NCCL_TIMEOUT"] = script_args.nccl_timeout
        os.environ["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = script_args.nccl_timeout

    # Log additional model args.
    if is_main_process():  # Only log on main process, not each individual GPU.
        run_name = resolve_mlflow_run_name(script_args)
        if run_name:
            mlflow.start_run(run_name=run_name)
        else:
            mlflow.start_run()
        utc_now = datetime.now(timezone.utc).isoformat()
        log_mlflow_params_if_main_process({
            "run_datetime_utc": utc_now,
            "attn_implementation": model_args.attn_implementation,
        })

    # Set seed for reproducibility.
    if training_args.seed is not None:
        set_seed(training_args.seed)
        logger.info(f"Random seed set: {training_args.seed}.")

    # Run the main training loop.
    train_function(model_args, script_args, training_args)

    if is_main_process():
        mlflow.end_run()

if __name__ == "__main__":
    main()
