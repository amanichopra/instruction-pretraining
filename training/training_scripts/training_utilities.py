import logging
import math
import os
import tarfile

import mlflow
import torch
from transformers import TrainerCallback, Trainer
from trl import SFTTrainer
from transformers.trainer_utils import get_last_checkpoint

from datasets import load_dataset
import glob
import time
from huggingface_hub import snapshot_download
import shutil

import boto3
from botocore.exceptions import ClientError
import json
from transformers.trainer_pt_utils import nested_detach

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

def _sp_compute_loss(accelerator, model, inputs, return_outputs):
    """SP-aware loss with nan-safe weighted aggregation across SP ranks.

    Mirrors deepspeed_sp_compute_loss but guards against ranks whose forward pass
    produces nan loss. Those ranks are excluded from the weighted average;
    their good_tokens are also excluded so the denominator stays correct.
    """
    from deepspeed.utils import groups as deepspeed_groups
    pc = accelerator.parallelism_config

    if "labels" not in inputs and "shift_labels" in inputs:
        inputs["labels"] = inputs["shift_labels"]

    sp_group = deepspeed_groups._get_sequence_parallel_group()
    outputs = model(**inputs)
    loss = outputs.loss

    losses_per_rank = torch.distributed.nn.functional.all_gather(loss, group=sp_group)
    good_tokens = (inputs["shift_labels"] != -100).view(-1).sum()
    good_tokens_per_rank = torch.distributed.nn.functional.all_gather(good_tokens, group=sp_group)

    nan_ranks = [r for r in range(pc.sp_size) if torch.isnan(losses_per_rank[r])]
    if nan_ranks and torch.distributed.get_rank(group=sp_group) == 0:
        dropped = sum(good_tokens_per_rank[r].item() for r in nan_ranks)
        total = sum(g.item() for g in good_tokens_per_rank)
        logging.getLogger(__name__).warning(
            f"Eval loop: nan loss on SP ranks {nan_ranks}  (excluded from eval loss average). "
            f"Dropped {dropped}/{total} good tokens ({100*dropped/max(total,1):.1f}%). "
            f"Cause: nan generated inside attention during eval forward."
        )

    _zero = torch.zeros((), device=loss.device, dtype=loss.dtype)
    total_loss = sum(
        (losses_per_rank[r] * good_tokens_per_rank[r]
        for r in range(pc.sp_size)
        if good_tokens_per_rank[r] > 0 and not torch.isnan(losses_per_rank[r])),
        _zero,
    )
    total_good_tokens = sum(
        (good_tokens_per_rank[r]
        for r in range(pc.sp_size)
        if good_tokens_per_rank[r] > 0 and not torch.isnan(losses_per_rank[r])),
        _zero,
    )
    if total_good_tokens == 0 and torch.distributed.get_rank(group=sp_group) == 0:
        logging.getLogger(__name__).warning(
            "Eval loop: all SP ranks produced nan loss  (no valid tokens to average over). "
            "Returning loss=0.0 to avoid nan in MLflow. Treat this eval step as invalid."
        )
    loss = total_loss / total_good_tokens.clamp(min=1)

    return (loss, outputs) if return_outputs else loss


class SPAwareMixin:
    """Trainer that applies DeepSpeed Ulysses SP during evaluation.

    Without these overrides, each GPU receives the full sequence during eval and
    ForCausalLMLoss materializes a full [batch, seq_len, vocab_size] tensor, causing OOM.
    More described here: https://github.com/huggingface/transformers/issues/46868"""

    def _is_sp_enabled(self):
        pc = getattr(self.accelerator, "parallelism_config", None)
        return pc is not None and pc.sp_backend == "deepspeed" and pc.sp_enabled

    def get_eval_dataloader(self, eval_dataset=None):
        dataloader = super().get_eval_dataloader(eval_dataset)
        if self._is_sp_enabled():
            dataloader = self.accelerator.deepspeed_ulysses_dl_adapter(dataloader, self.model_wrapped)
        return dataloader

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self._is_sp_enabled() and not model.training:
            return _sp_compute_loss(self.accelerator, model, inputs, return_outputs)
        return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        if not (self._is_sp_enabled() and "labels" not in inputs and "shift_labels" in inputs):
            return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)

        inputs = self._prepare_inputs(inputs)
        with torch.no_grad(), self.compute_loss_context_manager():
            loss, outputs = self.compute_loss(model, inputs, return_outputs=True)
        loss = loss.detach().mean()

        if prediction_loss_only:
            return (loss, None, None)

        if ignore_keys is None:
            ignore_keys = getattr(getattr(self.model, "config", None), "keys_to_ignore_at_inference", ["past_key_values"])
        if isinstance(outputs, dict):
            logits = tuple(v for k, v in outputs.items() if k not in ignore_keys + ["loss"])
        else:
            logits = outputs[1:]
        logits = nested_detach(logits)
        if len(logits) == 1:
            logits = logits[0]
        return (loss, logits, None)

class SPAwareTrainer(SPAwareMixin, Trainer): pass
class SPAwareSFTTrainer(SPAwareMixin, SFTTrainer): pass


def configure_logging(name: str) -> logging.Logger:
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        level = logging.INFO if is_main_process() else logging.WARNING
        logging.basicConfig(level=level, format=LOG_FORMAT)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO if is_main_process() else logging.WARNING)
    return logger


def is_main_process() -> bool:
    return not torch.distributed.is_initialized() or int(os.environ.get("RANK", "0")) == 0

class PerplexityCallback(TrainerCallback):
    """Callback to compute and log perplexity from eval loss metrics."""

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return control

        logger = logging.getLogger(__name__)
        loss_metrics = {
            k: v
            for k, v in metrics.items()
            if k.startswith("eval_") and k.endswith("_loss")
        }

        for loss_key, loss_value in loss_metrics.items():
            try:
                perplexity = math.exp(loss_value)
                perplexity_key = loss_key.replace("_loss", "_perplexity")
                metrics[perplexity_key] = perplexity
                logger.info(f"{perplexity_key}: {perplexity:.2f}")

                if mlflow.active_run() and is_main_process():
                    mlflow.log_metric(perplexity_key, perplexity, step=state.global_step)
                    logger.info(
                        f"Logged {perplexity_key} to MLflow at step {state.global_step}"
                    )

            except OverflowError:
                perplexity_key = loss_key.replace("_loss", "_perplexity")
                metrics[perplexity_key] = float("inf")
                logger.warning(f"Perplexity overflow for {loss_key}: loss is too high.")
                if mlflow.active_run() and is_main_process():
                    mlflow.log_metric(
                        perplexity_key, float("inf"), step=state.global_step
                    )

        return control


def is_model_path_dir(model_path: str):
    if os.path.isdir(model_path):
        return True
    return False


def log_mlflow_params_if_main_process(params: dict):
    if params and mlflow.active_run() and is_main_process():
        mlflow.log_params(params)


def log_mlflow_metrics_if_main_process(metrics: dict, step: int | None = None):
    if metrics and mlflow.active_run() and is_main_process():
        mlflow.log_metrics(metrics, step=step)


def export_hf_token_from_secret(script_args, logger: logging.Logger) -> bool:
    if not all(
        [
            script_args.aws_secret_manager_region,
            script_args.aws_secret_manager_secret_name,
            script_args.aws_secret_manager_key_name,
        ]
    ):
        return False

    hf_token = get_secret(
        logger=logger,
        secret_name=script_args.aws_secret_manager_secret_name,
        region_name=script_args.aws_secret_manager_region,
        key_name=script_args.aws_secret_manager_key_name,
    )
    os.environ.update({"HF_TOKEN": hf_token})
    logger.info("HF_TOKEN exported from AWS Secrets Manager.")
    return True


def get_model_save_dir(model_name_or_path: str, sm_model_dir_env: str = "SM_MODEL_DIR") -> str:
    parts = model_name_or_path.rstrip("/").split("/")
    model_name_for_save = "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
    sm_model_dir = os.environ.get(sm_model_dir_env)
    return (
        os.path.join(sm_model_dir, model_name_for_save)
        if sm_model_dir
        else os.path.join("/opt/ml/model", model_name_for_save)
    )

def load_jsonl_dataset_from_dir(path: str, split_name: str, logger: logging.Logger):
    """Load all JSONL files from a directory into a single dataset split."""
    data_files = sorted(glob.glob(os.path.join(path, "*.jsonl")))
    if not data_files:
        raise ValueError(f"No JSONL files found for {split_name} at path: {path}")
    logger.info(f"Loading samples from {data_files}...")
    dataset = load_dataset("json", data_files=data_files, split="train")
    logger.info(
        f"Loaded {len(dataset)} samples for {split_name} across {len(data_files)} files ({data_files})."
    )
    logger.info(f"Dataset features for {split_name}: {dataset.features}")
    return dataset

def prepare_sagemaker_model_dir(logger: logging.Logger, channel_path="/opt/ml/input/data/model"):
    """
    Ensures a SageMaker model channel containing model.tar.gz
    is extracted and returns the correct directory to load
    with AutoModel / AutoTokenizer.

    Returns:
        str: path to the directory containing config.json
    """

    logger.info(f"\nChecking model channel: {channel_path}")

    if not os.path.exists(channel_path):
        logger.info(f"Model channel path does not exist: {channel_path}. Not extracting.")
        return

    contents = os.listdir(channel_path)
    logger.info(f"Initial contents: {contents}")

    tar_path = None
    matching_artifacts = [f for f in contents if f.endswith('tar.gz')]
    if len(matching_artifacts) > 1:
        logger.warning(f"Multiple *.tar.gz files found: {matching_artifacts}. Using the first one: {matching_artifacts[0]}.")
    tar_path = os.path.join(channel_path, matching_artifacts[0]) if matching_artifacts else None


    # Extract if tar exists
    if tar_path:
        logger.info(f"Found model artifacts at {tar_path}. Extracting...")

        with tarfile.open(tar_path, "r:gz") as tar:
            # Use the data filter to reject archive entries that escape channel_path.
            tar.extractall(channel_path, filter="data")

        logger.info("Extraction complete.")
        contents = os.listdir(channel_path)
        logger.info(f"Contents after extraction: {str(contents)}")
    return

def stage_model_locally_if_needed(model_name_or_path: str, revision: str, logger, config_only: bool = False) -> str:
    if is_model_path_dir(model_name_or_path):
        return model_name_or_path

    staging_root = os.path.join(os.environ.get("HF_HOME", "/tmp"), "staged-models")
    local_model_dir = os.path.join(
        staging_root, model_name_or_path.replace("/", "--") + ("-config-only" if config_only else "") + "-" + (revision or "main").replace("/", "--")
    )
    ready_file = os.path.join(local_model_dir, ".download-complete")
    wait_timeout_seconds = 60 * 30 # This may need to be increased if the model or datasets are massive.
    poll_interval_seconds = 5

    os.makedirs(staging_root, exist_ok=True)

    # Use local rank so one process per node downloads the model
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if local_rank == 0:
        global_rank = int(os.environ.get("RANK", 0))
        # Stagger nodes by 30 seconds to avoid hitting the API simultaneously
        time.sleep((global_rank // 8) * 30)

        logger.info(f"Staging Hugging Face model repo locally at {local_model_dir}.")
        os.makedirs(local_model_dir, exist_ok=True)
        snapshot_download(
            repo_id=model_name_or_path,
            revision=revision,
            local_dir=local_model_dir,
            allow_patterns=["config.json", "tokenizer*", "special_tokens_map.json", "vocab.*", "merges.txt", "*.jinja"] if config_only else None,
            token=os.environ.get("HF_TOKEN"),
        )
        with open(ready_file, "w", encoding="utf-8") as f:
            f.write("ok")
        logger.info(f"Completed local model staging at {local_model_dir}.")
        return local_model_dir

    logger.warning(f"Rank {int(os.environ.get("RANK", "0"))} waiting for staged model at {local_model_dir}.")
    start_time = time.time()
    while not os.path.exists(ready_file):
        if time.time() - start_time > wait_timeout_seconds:
            raise TimeoutError(
                f"Timed out after {wait_timeout_seconds}s waiting for model staging at {local_model_dir}."
            )
        time.sleep(poll_interval_seconds)

    logger.warning(f"Rank {int(os.environ.get("RANK", "0"))} detected staged model at {local_model_dir}.")
    return local_model_dir

def log_disk_usage(logger, path="/tmp"):
    total, used, free = shutil.disk_usage(path)
    logger.info(f"[Disk usage for {path}]")
    logger.info(f"Total: {total / 1e9:.2f} GB")
    logger.info(f"Used:  {used / 1e9:.2f} GB")
    logger.info(f"Free:  {free / 1e9:.2f} GB")

def get_secret(logger: logging.Logger, secret_name: str, region_name: str | None, key_name: str) -> str:
    # Resolve the region: use passed value or default from the environment/session
    session = boto3.session.Session(region_name=region_name)
    region = session.region_name  # this will auto-fill from AWS env if None
    # Create a Secrets Manager client
    client = session.client(
        service_name='secretsmanager',
        region_name=region
    )

    try:
        logger.info("Fetching secret from AWS Secrets Manager")
        get_secret_value_response = client.get_secret_value(
            SecretId=secret_name
        )
    except ClientError as e:
        # For a list of exceptions thrown, see
        # https://docs.aws.amazon.com/secretsmanager/latest/apireference/API_GetSecretValue.html
        raise e

    secret = json.loads(get_secret_value_response["SecretString"])[key_name]
    return secret
