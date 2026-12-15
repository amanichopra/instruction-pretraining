"""Queue the SmolLM2-135M sft_low pretrain job on the stream-50b-v1 dataset (us-west-2 B200).

Single arm (sft_low), full ~48.8B-token epoch (will not finish in the plan window; checkpoints
are saved as it goes). Submitted to the nov13 plan; it queues behind whatever else is running
on the plan's single instance.
"""
import json
import shutil
import uuid
from pathlib import Path

import boto3
import sagemaker
from sagemaker.pytorch import PyTorch
from sagemaker.inputs import TrainingInput

PROJECT_ROOT = Path("/Users/I576044/Documents/Code/instruction-pretraining")
TRAINING_SCRIPTS = PROJECT_ROOT / "training" / "training_scripts"

AWS_REGION = "us-west-2"
PROFILE = "530615869953"
ROLE = "arn:aws:iam::530615869953:role/training-nova-sagemaker-execution-role"
BUCKET = "training-nova-models-us-west-2"
TRAINING_IMAGE_URI = f"530615869953.dkr.ecr.{AWS_REGION}.amazonaws.com/nova-training-images:cu130-torch2141-py312-ubuntu22.04"
TRAINING_PLAN = "arn:aws:sagemaker:us-west-2:530615869953:training-plan/nova-training-rlexp-nov13"
MLFLOW_TRACKING_ARN = "arn:aws:sagemaker:us-west-2:530615869953:mlflow-app/app-KS4KD6VGKHQ6"
MLFLOW_EXPERIMENT_NAME = "instruction-pretraining-smollm2-135m-stream50b"

JSONL_S3_URI = "s3://training-nova-models-us-west-2/instruction-pretraining/jsonl-corpora/stream-50b-v1"
ARM = "sft_low"
CONFIG_FILE = "SmolLM2-135M-stream50b-sft_low.yaml"

TRAINING_INSTANCE_TYPE = "ml.p6-b200.48xlarge"
NUM_GPUS = 8          # 8 B200 GPUs on one p6-b200.48xlarge
NUM_MACHINES = 1
MAX_PENDING_SECONDS = 86400  # queue behind other jobs on the plan's single instance

boto_sess = boto3.Session(region_name=AWS_REGION, profile_name=PROFILE)
sagemaker_sess = sagemaker.Session(boto_session=boto_sess, default_bucket=BUCKET)


def read_export_manifest():
    from urllib.parse import urlparse
    uri = urlparse(JSONL_S3_URI)
    return json.loads(boto_sess.client("s3").get_object(
        Bucket=uri.netloc, Key=uri.path.strip("/") + "/manifest.json")["Body"].read())


manifest = read_export_manifest()
assert ARM in manifest["arms"], manifest["arms"]

# Verify the recipe matches this dataset + the retention/batch intent before shipping.
import yaml
text = (TRAINING_SCRIPTS / "recipes" / CONFIG_FILE).read_text()
r = yaml.safe_load(text)
assert "warmup_ratio" not in text and r["warmup_steps"] == 0.02
assert r["save_total_limit"] is None and r["save_steps"] == 1000, "want keep-all + save_steps=1000"
assert r["dp_size"] == NUM_GPUS * NUM_MACHINES == 8 and r["gradient_accumulation_steps"] == 2
assert r["max_seq_length"] * r["per_device_train_batch_size"] * NUM_GPUS * NUM_MACHINES * r["gradient_accumulation_steps"] == 262144
assert r["expected_train_tokens"] == manifest["tokens"]["train"][ARM] == 48755111445, "token count mismatch vs manifest"
# ddp_timeout must exceed rank-0 data-prep time (57M-doc tokenize took ~2h45m; default 7200s=2h
# was too short and tripped the NCCL watchdog). 10h gives generous headroom.
assert r["ddp_timeout"] >= 36000, "ddp_timeout too low for 50B-dataset data prep"
# eval only on the arms this dataset actually has (raw, sft_low -- no sft_high)
assert set(json.loads(r["eval_dataset_paths"])) == set(manifest["arms"]) == {"raw", "sft_low"}
print("Recipe checks passed: stream-50b sft_low, keep-all @ save_steps=1000, 262144-token batch, 48.8B expected tokens.")


# The v2 SDK does not expose the training-plan queue timeout directly.
def set_pending_limit(params, **kwargs):
    if params.get("ResourceConfig", {}).get("TrainingPlanArn") == TRAINING_PLAN:
        params.setdefault("StoppingCondition", {})["MaxPendingTimeInSeconds"] = MAX_PENDING_SECONDS


sagemaker_sess.sagemaker_client.meta.events.register(
    "before-parameter-build.sagemaker.CreateTrainingJob", set_pending_limit,
    unique_id="pretrain-training-plan-pending-limit",
)

# Stage the generic Nova trainer files + the one recipe.
source_dir = PROJECT_ROOT / "artifacts" / ("pretrain-stream50b-source-" + str(uuid.uuid4()))
source_dir.mkdir(parents=True)
for name in ("pretrain.py", "training_utilities.py", "accelerate_sagemaker_train.sh"):
    shutil.copy2(TRAINING_SCRIPTS / name, source_dir / name)
shutil.copytree(TRAINING_SCRIPTS / "accelerate", source_dir / "accelerate")
(source_dir / "recipes").mkdir()
shutil.copy2(TRAINING_SCRIPTS / "recipes" / CONFIG_FILE, source_dir / "recipes" / CONFIG_FILE)

job_id = str(uuid.uuid4())
prefix = f"s3://{BUCKET}/instruction-pretraining/jsonl-runs/{job_id}"
estimator = PyTorch(
    image_uri=TRAINING_IMAGE_URI, entry_point="accelerate_sagemaker_train.sh", source_dir=str(source_dir),
    instance_type=TRAINING_INSTANCE_TYPE, instance_count=NUM_MACHINES, training_plan=TRAINING_PLAN,
    role=ROLE, base_job_name="nova-training-smollm2-stream50b-sft-low",
    volume_size=500, py_version="py312", max_run=432000,
    checkpoint_s3_uri=prefix + "/checkpoints",
    checkpoint_local_path="/opt/ml/checkpoints", output_path=prefix + "/output",
    environment={"MLFLOW_EXPERIMENT_NAME": MLFLOW_EXPERIMENT_NAME,
                 "MLFLOW_TRACKING_URI": MLFLOW_TRACKING_ARN,
                 "MLFLOW_TAGS": json.dumps({"arm": ARM, "initialization": "random", "source.sm_job_id": job_id,
                                            "dataset": "stream-50b-v1", "jsonl_fingerprint": manifest["fingerprint"],
                                            "retain": "all"})},
    hyperparameters={"num_process": NUM_GPUS, "config": f"recipes/{CONFIG_FILE}",
                     "script": "pretrain.py", "job_id": job_id, "accelerate_config": "accelerate/zero2.yaml"},
    sagemaker_session=sagemaker_sess, disable_profiler=True, debugger_hook_config=False,
)
channels = {"train": TrainingInput(JSONL_S3_URI + f"/{ARM}/train", input_mode="File", distribution="FullyReplicated"),
            "assets": TrainingInput(JSONL_S3_URI + "/assets", input_mode="File", distribution="FullyReplicated")}
channels.update({f"eval_{a}": TrainingInput(JSONL_S3_URI + f"/{a}/validation", input_mode="File", distribution="FullyReplicated")
                 for a in manifest["arms"]})
estimator.fit(channels, wait=False)
name = estimator.latest_training_job.name
url = f"https://{AWS_REGION}.console.aws.amazon.com/sagemaker/home?region={AWS_REGION}#/jobs/{name}"
RECEIPT = PROJECT_ROOT / "artifacts" / ("pretrain-stream50b-launch-" + str(uuid.uuid4())[:8] + ".json")
RECEIPT.write_text(json.dumps({"jsonl_s3_uri": JSONL_S3_URI, "region": AWS_REGION, "arm": ARM,
                               "job_name": name, "console_url": url,
                               "checkpoints": estimator.checkpoint_s3_uri}, indent=2))
print("JOB", name)
print("CONSOLE", url)
print("RECEIPT", RECEIPT)
