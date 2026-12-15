"""Re-run SmolLM2 raw + sft_low on the ap-south-1 B200 plan, keeping ALL checkpoints.

Launches both arms (SmolLM2-135M, raw + sft_low) for the new region/instance:
  - region ap-south-1, image in ap-south-1 ECR, plan training-nova-aribav53
  - 1x ml.p6-b200.48xlarge (8 B200 GPUs); num_machines=1, num_process=8
  - recipes already edited: save_steps=100, save_total_limit=null (keep all),
    dp_size=8, gradient_accumulation_steps=2 (same 262,144-token global batch)
  - corpus + MLflow are region-local (ap-south-1); no cross-region access.

Both arms are submitted; the plan's single instance serializes them.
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

AWS_REGION = "ap-south-1"
PROFILE = "530615869953"
ROLE = "arn:aws:iam::530615869953:role/training-nova-sagemaker-execution-role"
BUCKET = "training-nova-models-ap-south-1"
TRAINING_IMAGE_URI = f"530615869953.dkr.ecr.{AWS_REGION}.amazonaws.com/nova-training-images:cu130-torch2141-py312-ubuntu22.04"
TRAINING_PLAN = "arn:aws:sagemaker:ap-south-1:530615869953:training-plan/training-nova-aribav53"
MLFLOW_TRACKING_ARN = f"arn:aws:sagemaker:{AWS_REGION}:530615869953:mlflow-app/app-TJXILUSDPNVJ"
MLFLOW_EXPERIMENT_NAME = "instruction-pretraining-smollm2-135m-jsonl-apsouth"

# Region-local corpus copy (same key suffix as us-west-2).
JSONL_S3_URI = "s3://training-nova-models-ap-south-1/instruction-pretraining/jsonl-corpora/3ae35c5a44525026c0c7bc2e886c0315556880fcdf59be104ea7f5938018e25c"
ARMS = ("raw", "sft_low")
MODEL_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"

TRAINING_INSTANCE_TYPE = "ml.p6-b200.48xlarge"
NUM_GPUS = 8          # B200 GPUs on one p6-b200.48xlarge
NUM_MACHINES = 1
MAX_PENDING_SECONDS = 86400  # queue for the plan's single instance

CONFIG_FILES = {arm: f"SmolLM2-135M-jsonl-{arm}.yaml" for arm in ARMS}

boto_sess = boto3.Session(region_name=AWS_REGION, profile_name=PROFILE)
sagemaker_sess = sagemaker.Session(boto_session=boto_sess, default_bucket=BUCKET)


def read_export_manifest():
    from urllib.parse import urlparse
    uri = urlparse(JSONL_S3_URI)
    return json.loads(boto_sess.client("s3").get_object(
        Bucket=uri.netloc, Key=uri.path.strip("/") + "/manifest.json")["Body"].read())


manifest = read_export_manifest()
assert set(ARMS) <= set(manifest["arms"]), manifest["arms"]

# Confirm the recipe changes are present before shipping anything.
import yaml
for arm, fname in CONFIG_FILES.items():
    text = (TRAINING_SCRIPTS / "recipes" / fname).read_text()
    assert "warmup_ratio" not in text and "warmup_steps: 0.02" in text, f"{fname} warmup fix missing"
    r = yaml.safe_load(text)
    assert r["save_total_limit"] is None, f"{fname} save_total_limit must be null (keep all)"
    assert r["save_steps"] == 100, f"{fname} save_steps must be 100"
    assert r["dp_size"] == NUM_GPUS * NUM_MACHINES == 8, f"{fname} dp_size must be 8"
    assert r["gradient_accumulation_steps"] == 2, f"{fname} grad_accum must be 2"
    # same global batch as the original 16-GPU run
    assert r["max_seq_length"] * r["per_device_train_batch_size"] * NUM_GPUS * NUM_MACHINES * r["gradient_accumulation_steps"] == 262144
print("Recipe checks passed: keep-all checkpoints, save_steps=100, 8-GPU batch == 262144 tokens.")


# The v2 SDK does not expose the training-plan queue timeout directly.
def set_pending_limit(params, **kwargs):
    if params.get("ResourceConfig", {}).get("TrainingPlanArn") == TRAINING_PLAN:
        params.setdefault("StoppingCondition", {})["MaxPendingTimeInSeconds"] = MAX_PENDING_SECONDS


sagemaker_sess.sagemaker_client.meta.events.register(
    "before-parameter-build.sagemaker.CreateTrainingJob", set_pending_limit,
    unique_id="pretrain-training-plan-pending-limit",
)

# Stage only the generic Nova trainer files.
source_dir = PROJECT_ROOT / "artifacts" / ("pretrain-apsouth-source-" + str(uuid.uuid4()))
source_dir.mkdir(parents=True)
for name in ("pretrain.py", "training_utilities.py", "accelerate_sagemaker_train.sh"):
    shutil.copy2(TRAINING_SCRIPTS / name, source_dir / name)
shutil.copytree(TRAINING_SCRIPTS / "accelerate", source_dir / "accelerate")
(source_dir / "recipes").mkdir()
for name in CONFIG_FILES.values():
    shutil.copy2(TRAINING_SCRIPTS / "recipes" / name, source_dir / "recipes" / name)

ESTIMATORS, launch_jobs = {}, {}
RECEIPT = PROJECT_ROOT / "artifacts" / ("pretrain-apsouth-launch-" + str(uuid.uuid4())[:8] + ".json")
for arm in ARMS:
    job_id = str(uuid.uuid4())
    prefix = f"s3://{BUCKET}/instruction-pretraining/jsonl-runs/{job_id}"
    estimator = PyTorch(
        image_uri=TRAINING_IMAGE_URI, entry_point="accelerate_sagemaker_train.sh", source_dir=str(source_dir),
        instance_type=TRAINING_INSTANCE_TYPE, instance_count=NUM_MACHINES, training_plan=TRAINING_PLAN,
        role=ROLE, base_job_name=f"nova-training-smollm2-pretrain-{arm.replace('_', '-')}",
        volume_size=300, py_version="py312", max_run=432000,
        checkpoint_s3_uri=prefix + "/checkpoints",
        checkpoint_local_path="/opt/ml/checkpoints", output_path=prefix + "/output",
        environment={"MLFLOW_EXPERIMENT_NAME": MLFLOW_EXPERIMENT_NAME,
                     "MLFLOW_TRACKING_URI": MLFLOW_TRACKING_ARN,
                     "MLFLOW_TAGS": json.dumps({"arm": arm, "initialization": "random", "source.sm_job_id": job_id,
                                                "jsonl_fingerprint": manifest["fingerprint"], "retain": "all"})},
        hyperparameters={"num_process": NUM_GPUS, "config": f"recipes/{CONFIG_FILES[arm]}",
                         "script": "pretrain.py", "job_id": job_id, "accelerate_config": "accelerate/zero2.yaml"},
        sagemaker_session=sagemaker_sess, disable_profiler=True, debugger_hook_config=False,
    )
    channels = {"train": TrainingInput(JSONL_S3_URI + f"/{arm}/train", input_mode="File", distribution="FullyReplicated"),
                "assets": TrainingInput(JSONL_S3_URI + "/assets", input_mode="File", distribution="FullyReplicated")}
    channels.update({f"eval_{a}": TrainingInput(JSONL_S3_URI + f"/{a}/validation", input_mode="File", distribution="FullyReplicated")
                     for a in manifest["arms"]})
    estimator.fit(channels, wait=False)
    ESTIMATORS[arm] = estimator
    name = estimator.latest_training_job.name
    url = f"https://{AWS_REGION}.console.aws.amazon.com/sagemaker/home?region={AWS_REGION}#/jobs/{name}"
    launch_jobs[arm] = {"job_name": name, "console_url": url, "checkpoints": estimator.checkpoint_s3_uri}
    RECEIPT.write_text(json.dumps({"jsonl_s3_uri": JSONL_S3_URI, "region": AWS_REGION, "jobs": launch_jobs}, indent=2))
    print(arm, name)
print("RELAUNCH_RECEIPT", RECEIPT)
print(json.dumps({arm: j["job_name"] for arm, j in launch_jobs.items()}))
