"""Nova JSONL pretraining: optional random initialization and preformatted text."""
from dataclasses import dataclass
from datetime import datetime, timezone
from distutils.util import strtobool
import json
import math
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
from accelerate.utils import ParallelismConfig, DeepSpeedSequenceParallelConfig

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
    packing_strategy: str = "wrapped"  # Preserve all tokens, including long documents.
    dataset_text_field: str = "text"  # Field containing the text for CPT.
    tokenizer_name_or_path: str = None
    max_seq_length: int = 4096
    aws_secret_manager_region: str = None
    aws_secret_manager_secret_name: str = None
    aws_secret_manager_key_name: str = None
    job_id: str = None
    nccl_timeout: str = ""
    initialize_from_scratch: bool = False
    add_bos_token: bool = True
    add_eos_token: bool = True
    validate_token_counts: bool = False
    expected_train_tokens: int = 0
    expected_parameters: int = 0
    padding_free: bool = True
    dataset_num_proc: int = 8


logger = configure_logging(__name__)


class PretrainingTrainer(SPAwareTrainer):
    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.args.lr_scheduler_type == "warmup_stable_decay":
            kwargs = dict(self.args.lr_scheduler_kwargs)
            warmup = self.args.get_warmup_steps(num_training_steps)
            ratio = kwargs.pop("decay_ratio", None)
            if ratio is not None:
                if not 0 < ratio < 1 or "num_decay_steps" in kwargs:
                    raise ValueError("WSD requires 0 < decay_ratio < 1, without explicit num_decay_steps")
                kwargs["num_decay_steps"] = max(1, math.ceil(num_training_steps * ratio))
            decay = kwargs.get("num_decay_steps")
            if not isinstance(decay, int) or not 0 < decay <= num_training_steps - warmup:
                raise ValueError("WSD decay steps must fit after warmup")
            self.args.lr_scheduler_kwargs = kwargs
            logger.info(f"WSD schedule: total={num_training_steps}, warmup={warmup}, "
                        f"stable={num_training_steps - warmup - decay}, decay={decay}, "
                        f"peak_lr={self.args.learning_rate}, min_lr_ratio={kwargs.get('min_lr_ratio', 0)}")
        return super().create_scheduler(num_training_steps, optimizer=optimizer)


def resolve_mlflow_run_name(script_args: ScriptArguments) -> str | None:
    return script_args.job_id


def log_disk_usage(path="/tmp"):
    total, used, free = shutil.disk_usage(path)
    logger.info(f"[Disk usage for {path}]")
    logger.info(f"Total: {total / 1e9:.2f} GB")
    logger.info(f"Used:  {used / 1e9:.2f} GB")
    logger.info(f"Free:  {free / 1e9:.2f} GB")


def batched_tokenize(examples, tokenizer, add_bos_token=True, add_eos_token=True,
                     text_field="text", validate_token_counts=False):
    # Text may already contain the exact ChatML delimiters and EOS boundaries.
    input_ids = tokenizer(examples[text_field], add_special_tokens=False,
                          truncation=False, padding=False)["input_ids"]
    if validate_token_counts and "token_count" not in examples:
        raise ValueError("validate_token_counts requires token_count in each JSONL row")
    for i, tokens in enumerate(input_ids):
        if add_bos_token and tokenizer.bos_token_id is not None and (not tokens or tokens[0] != tokenizer.bos_token_id):
            tokens.insert(0, tokenizer.bos_token_id)
        if add_eos_token:
            if tokenizer.eos_token_id is None:
                raise ValueError("add_eos_token requires a tokenizer EOS")
            tokens.append(tokenizer.eos_token_id)
        if validate_token_counts and len(tokens) != examples["token_count"][i]:
            source = examples.get("source_id", [None] * len(input_ids))[i]
            raise ValueError(f"Token count changed for source {source}: {len(tokens)} != {examples['token_count'][i]}")
    return {"input_ids": input_ids}


def token_count(dataset):
    import pyarrow.compute as pc
    return sum(pc.sum(pc.list_value_length(batch["input_ids"])).as_py() or 0
               for batch in dataset.with_format("arrow").iter(batch_size=16384))


def pack_without_loss(dataset, seq_length, strategy):
    before = token_count(dataset)
    packed = pack_dataset(dataset, seq_length, strategy)
    after = token_count(packed)
    if strategy in ("bfd", "bfd_split"):
        # BFD bin-packs WHOLE documents into bins of <= seq_length. Any single document longer
        # than seq_length cannot be placed and is dropped, so a SMALL token loss is expected and
        # benign (we chose seq_length knowing the ~0.5% over-length tail would be dropped).
        # Only an implausibly large loss (>1%) signals a real bug.
        lost = before - after
        frac = lost / max(before, 1)
        if frac > 0.01:
            raise ValueError(f"BFD dropped {frac:.2%} of tokens ({before} -> {after}); "
                             f"over-length docs beyond seq_length={seq_length}? expected <1%.")
        logger.info(f"BFD packing ({strategy}): {before} -> {after} tokens "
                    f"(dropped {lost} = {frac:.3%}, over-length docs > {seq_length}).")
    elif before != after:
        raise ValueError(f"Packing discarded tokens: {before} -> {after}; use packing_strategy=wrapped")
    return packed


def stage_metadata(path_or_id, revision):
    """Config/tokenizer only; never fetch model weights for random initialization."""
    if os.path.isdir(path_or_id):
        return path_or_id
    return snapshot_download(repo_id=path_or_id, revision=revision,
                             allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"])


def load_pretraining_model(model_path, model_args, script_args, training_args):
    dtype = model_args.dtype
    if dtype not in ("auto", None):
        dtype = getattr(torch, dtype)
    if script_args.initialize_from_scratch:
        config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        set_seed(training_args.seed)  # Reset after data preparation for identical initialization.
        model = AutoModelForCausalLM.from_config(config, attn_implementation=model_args.attn_implementation, dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
                    attn_implementation=model_args.attn_implementation, dtype=dtype,
                    low_cpu_mem_usage=True if not strtobool(os.environ.get("ACCELERATE_USE_DEEPSPEED", "false")) else None)
    if model_args.attn_implementation in ("flash_attention_4", "flash_attention_3"):
        want = model_args.attn_implementation
        if model.config._attn_implementation != want:
            raise ValueError(f"{want} was requested but the model selected "
                             f"{model.config._attn_implementation}")
        logger.info(f"Verified model attention backend: {want}")
    if script_args.expected_parameters:
        actual = sum(getattr(p, "ds_numel", p.numel()) for p in model.parameters())
        if actual != script_args.expected_parameters:
            raise ValueError(f"Parameter count changed: {actual} != {script_args.expected_parameters}")
    return model


def train_function(
    model_args: ModelConfig,
    script_args: ScriptArguments,
    training_args: TrainingArguments,
):
    """Train all JSONL text with causal-LM loss, from random or pretrained weights."""

    logger.info(f"Model parameters: {model_args}")
    logger.info(f"Script parameters: {script_args}")
    logger.info(f"Training parameters: {training_args}")
    if model_args.attn_implementation == "flash_attention_4":
        from importlib.metadata import version
        from flash_attn.cute import flash_attn_func, flash_attn_varlen_func
        if not torch.cuda.is_available():
            raise ValueError("FlashAttention 4 requires a CUDA device")
        logger.info(f"FlashAttention 4 preflight: version={version('flash-attn-4')}, "
                    f"GPU={torch.cuda.get_device_name()}, dense={flash_attn_func.__module__}, "
                    f"varlen={flash_attn_varlen_func.__module__}")
    elif model_args.attn_implementation == "flash_attention_3":
        # FA3 (Dao-AILab hopper build) — B200-safe varlen, unlike FA4 4.0.0b30 on sm_100.
        if not torch.cuda.is_available():
            raise ValueError("FlashAttention 3 requires a CUDA device")
        try:
            from importlib.metadata import version as _ver
            import flash_attn_interface  # FA3 hopper package
            logger.info(f"FlashAttention 3 preflight: GPU={torch.cuda.get_device_name()}, "
                        f"module={flash_attn_interface.__name__}")
        except Exception as e:
            logger.info(f"FlashAttention 3 preflight: GPU={torch.cuda.get_device_name()} "
                        f"(fa3 interface import note: {e})")

    eval_datasets, tokenized_evals, eval_dataset_stats = {}, {}, {}
    total_eval_tokens = 0
    # Load pre-split train/eval datasets.
    logger.info("Loading pre-split train/eval datasets...")

    train_dataset = load_jsonl_dataset_from_dir(
        script_args.train_dataset_path, "train", logger
    )
    logger.warning(f"Sample from training dataset: {train_dataset[0]}. Rank {training_args.process_index}")

    # Load paths containing eval datasets.
    if script_args.eval_dataset_paths:
        eval_paths = json.loads(script_args.eval_dataset_paths)

        eval_datasets = {}
        for name, path in eval_paths.items():
            logger.info(f"Loading '{name}' from {path}...")
            eval_dataset = load_jsonl_dataset_from_dir(path, name, logger)
            eval_datasets[name] = eval_dataset
            logger.info(f"Sample from eval dataset '{name}': {eval_dataset[0]}")

    # Extracting model.tar.gz if exists.
    prepare_sagemaker_model_dir(logger)

    model_load_path = (stage_metadata(model_args.model_name_or_path, model_args.model_revision)
                       if script_args.initialize_from_scratch else stage_model_locally_if_needed(
                           model_args.model_name_or_path, model_args.model_revision, logger))
    if script_args.tokenizer_name_or_path:
        tokenizer_load_path = stage_metadata(script_args.tokenizer_name_or_path, model_args.model_revision)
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
    num_workers = min(os.cpu_count() or 1, script_args.dataset_num_proc)
    if num_workers < 1:
        raise ValueError("dataset_num_proc must be positive")
    if num_workers == 1:
        num_workers = None  # Datasets otherwise launches a subprocess even for one worker.
    tokenize_kwargs = {"tokenizer": tokenizer, "add_bos_token": script_args.add_bos_token,
                       "add_eos_token": script_args.add_eos_token, "text_field": script_args.dataset_text_field,
                       "validate_token_counts": script_args.validate_token_counts}
    log_disk_usage("/tmp")

    # Each host has its own cache. Build it once per host before other GPU ranks
    # load it, instead of having every rank launch competing tokenizer workers.
    with training_args.main_process_first(local=True, desc="training tokenization and packing"):
        tokenized_train = train_dataset.map(
            batched_tokenize,
            batched=True,
            fn_kwargs=tokenize_kwargs,
            remove_columns=train_dataset.column_names,
            num_proc=num_workers,
            desc="Tokenizing training data"
        )
        tokenized_train = pack_without_loss(tokenized_train, script_args.max_seq_length, script_args.packing_strategy)

    # The above function is expensive and can cause timeout errors if ranks lose synchronization, so we call it after packing to ensure all ranks are synchronized before moving on to the next step.
    training_args.distributed_state.wait_for_everyone()

    logger.info(f"Training dataset tokenized: {len(tokenized_train)} samples.")

    # Tokenize eval dataset(s).
    if script_args.eval_dataset_paths:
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
                    fn_kwargs=tokenize_kwargs,
                    remove_columns=dataset.column_names,
                    num_proc=num_workers,
                    desc="Tokenizing eval data"
                )
                tokenized_evals[name] = pack_without_loss(tokenized_eval, script_args.max_seq_length, script_args.packing_strategy)
            logger.info(
                f"Eval dataset '{name}' tokenized: {len(tokenized_evals[name])} samples."
            )

    # Calculate total train tokens after packing.
    total_train_tokens_tensor = torch.zeros(1, dtype=torch.long).to(training_args.device)
    if is_main_process(): # Only compute on main rank.
        total_train_tokens = token_count(tokenized_train)
        total_train_tokens_tensor[0] = total_train_tokens
        logger.info(f"Main process calculated {total_train_tokens} tokens.")
    if torch.distributed.is_initialized():
        torch.distributed.broadcast(total_train_tokens_tensor, src=0) # Broadcast to all ranks.
    total_train_tokens = total_train_tokens_tensor.item()
    if script_args.expected_train_tokens:
        if script_args.packing_strategy in ("bfd", "bfd_split"):
            # BFD drops documents longer than max_seq_length, so the packed count is slightly
            # BELOW the raw budget. A small shortfall (<1%) is expected and benign; only a large
            # shortfall signals a real bug.
            frac = (script_args.expected_train_tokens - total_train_tokens) / script_args.expected_train_tokens
            if frac > 0.01:
                raise ValueError(f"BFD training token total {total_train_tokens} is {frac:.2%} below "
                                 f"expected {script_args.expected_train_tokens} (>1%); data loss?")
            logger.info(f"BFD training tokens {total_train_tokens} vs budget "
                        f"{script_args.expected_train_tokens} (dropped {frac:.3%} over-length docs).")
        elif total_train_tokens != script_args.expected_train_tokens:
            raise ValueError(f"Training input token total changed: {total_train_tokens} != {script_args.expected_train_tokens}")
    training_args.distributed_state.wait_for_everyone() # Sync all ranks before and reset NCLL clock before moving on.


    avg_train_seq_length = (
        total_train_tokens / len(tokenized_train) if len(tokenized_train) > 0 else 0
    )  # This should be max_seq_length for fixed_size_packing, but may be lower for document_aware_packing.

    # Calculate total eval tokens after packing.
    if script_args.eval_dataset_paths:  # Only calculate on main process.
        total_eval_tokens = 0
        eval_dataset_stats = {}
        for name, dataset in tokenized_evals.items():
            eval_tokens = token_count(dataset)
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

    logger.info(f"Loading model from {model_load_path}; random initialization={script_args.initialize_from_scratch}")
    model = load_pretraining_model(model_load_path, model_args, script_args, training_args)
    training_args.distributed_state.wait_for_everyone()

    data_collator = DataCollatorForLanguageModeling(
        pad_token_id=tokenizer.pad_token_id,
        padding_free=script_args.padding_free,  # True requires a compatible FlashAttention backend.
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

    # Initialize the trainer.
    trainer = PretrainingTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_evals,
        data_collator=data_collator,
        processing_class=tokenizer,
        callbacks=[PerplexityCallback()],
    )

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

    checkpoint_root = "/opt/ml/input/data/chkpt" if os.path.isdir("/opt/ml/input/data/chkpt") else training_args.output_dir
    last_checkpoint = get_last_checkpoint(checkpoint_root) if os.path.isdir(checkpoint_root) else None
    logger.info(f"Resume checkpoint: {last_checkpoint}")
    # Training loop.
    training_args.distributed_state.wait_for_everyone() # Synchronize all ranks before training to reset the NCCL clock.
    logger.info(f'Starting training {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} for {training_args.num_train_epochs} epochs.')
    logger.warning(f"Process {training_args.process_index} is ready to train on {os.environ.get('SM_CURRENT_HOST')}. Ensure that all ranks are being used.") # Log on all ranks to ensure .train() will be called on all ranks.
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)
    if (tokenized_evals and training_args.eval_strategy == "steps" and
            trainer.state.global_step % trainer.state.eval_steps != 0):
        final_eval = trainer.evaluate()
        if is_main_process():
            trainer.save_metrics("eval", final_eval)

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
            tokenized_test = dataset.map(
                batched_tokenize,
                batched=True,
                fn_kwargs=tokenize_kwargs,
                remove_columns=dataset.column_names, # Crucial: drops the raw 'text' column
                num_proc=num_workers,
                desc="Tokenizing test data"
            )
            tokenized_test = pack_without_loss(tokenized_test, script_args.max_seq_length, script_args.packing_strategy)
            tokenized_test_sets[name] = tokenized_test

            # Calculate tokens for this test set.
            test_tokens = token_count(tokenized_test)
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
            {"tags": ["sagemaker", model_args.model_name_or_path, "CPT"]}
        )
        logger.info("Model card created.")

    logger.info("Pretraining complete.")


def main():
    """Parse arguments and launch training."""
    parser = TrlParser((ModelConfig, ScriptArguments, TrainingArguments))
    model_args, script_args, training_args = parser.parse_args_and_config()

    export_hf_token_from_secret(script_args, logger)

    if script_args.sp_size > 1:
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
