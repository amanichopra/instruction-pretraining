"""Queue stream-50b jobs on the nov14-16 plan (us-west-2 p5en, 1 instance / 8 GPUs each).

Two modes (pick with --arm, and --resume-from for a continuation):
  * raw   : fresh 50B-token raw pretrain
  * sft_low --resume-from <ckpt_s3>: resume sft_low from an existing checkpoint prefix

Both: 1x ml.p5en.48xlarge (8 GPUs), dataset_num_proc=64 (fast tokenization), keep-all
checkpoints, 262,144-token global batch. Submitted to the plan; they queue behind other jobs.

Resume wiring: pretrain.py looks for a `chkpt` channel at /opt/ml/input/data/chkpt
(get_last_checkpoint), so --resume-from mounts the prior checkpoints there AND reuses that
same S3 prefix as checkpoint_s3_uri so new checkpoints continue the sequence.
"""
import argparse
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

PROFILE = "530615869953"
ROLE = "arn:aws:iam::530615869953:role/training-nova-sagemaker-execution-role"
MLFLOW_EXPERIMENT_NAME = "instruction-pretraining-smollm2-135m-stream50b"
MAX_PENDING_SECONDS = 86400
NUM_GPUS = 8  # per instance (p5/p5en = 8 GPUs). Node count is --instances (NUM_MACHINES below).

# Per-region deployment targets. The stream-50b corpus is mirrored in both regions
# (verified: 1682 train shards each). us-east-2 uses the scm-nov18-nov20 plan on p5en (H100).
REGIONS = {
    "us-west-2": {
        "bucket": "training-nova-models-us-west-2",
        "plan": "arn:aws:sagemaker:us-west-2:530615869953:training-plan/nova-training-rl-exp-nov18-20",
        "mlflow": "arn:aws:sagemaker:us-west-2:530615869953:mlflow-app/app-KS4KD6VGKHQ6",
        "instance": "ml.p6-b200.48xlarge",
    },
    "us-east-2": {
        "bucket": "training-nova-models",
        "plan": "arn:aws:sagemaker:us-east-2:530615869953:training-plan/nova-training-scm-nov18-nov20",
        "mlflow": "arn:aws:sagemaker:us-east-2:530615869953:mlflow-app/app-3ARGSVIQGANC",
        "instance": "ml.p5en.48xlarge",
    },
}

EXPECTED_TOKENS = {"raw": 50000000093, "sft_low": 48755111445}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=["raw", "sft_low"])
    ap.add_argument("--region", default="us-west-2", choices=list(REGIONS),
                    help="deployment region (selects bucket/plan/mlflow/instance/image)")
    ap.add_argument("--resume-from", default=None,
                    help="existing checkpoint S3 prefix to resume from (sft_low continuation)")
    ap.add_argument("--bfd", action="store_true",
                    help="sft_low only: use the BFD-packed recipe (bfd + padding_free + seq 8192, "
                         "pdb 4) instead of the wrapped recipe. Fresh run, not a resume.")
    ap.add_argument("--model", default="135M", choices=["135M", "360M", "1.7B"],
                    help="model size: 135M (default), 360M (SmolLM2-360M, assets-360m), or 1.7B "
                         "(SmolLM2-1.7B, assets-1p7b). 360M/1.7B are bfd-only, grad-ckpt, pdb 8.")
    ap.add_argument("--instances", type=int, default=1,
                    help="number of p5en instances for this ONE job (multi-node data parallel via "
                         "accelerate; the entrypoint reads SM_HOSTS). dp_size in the recipe MUST equal "
                         "8*instances. Plan must have capacity. Default 1.")
    ap.add_argument("--plan", default=None,
                    help="override the training-plan ARN for the selected --region (e.g. to resume "
                         "on a different plan than the region default).")
    ap.add_argument("--instance", default=None,
                    help="override the instance type (must match --plan's reserved capacity; an "
                         "8-GPU node, so dp_size must equal 8*--instances, e.g. ml.p5.48xlarge vs "
                         "ml.p5en.48xlarge).")
    args = ap.parse_args()
    arm = args.arm
    NUM_MACHINES = args.instances
    assert NUM_MACHINES >= 1, "--instances must be >= 1"

    rc = REGIONS[args.region]
    AWS_REGION = args.region
    BUCKET = rc["bucket"]
    TRAINING_PLAN = args.plan or rc["plan"]
    MLFLOW_TRACKING_ARN = rc["mlflow"]
    TRAINING_INSTANCE_TYPE = args.instance or rc["instance"]
    TRAINING_IMAGE_URI = (f"530615869953.dkr.ecr.{AWS_REGION}.amazonaws.com/"
                          "nova-training-images:cu130-torch2141-py312-ubuntu22.04")
    JSONL_S3_URI = f"s3://{BUCKET}/instruction-pretraining/jsonl-corpora/stream-50b-v1"
    print(f"Region {AWS_REGION}: instance={TRAINING_INSTANCE_TYPE} plan={TRAINING_PLAN}")

    if args.bfd:
        assert arm in ("sft_low", "raw"), "--bfd defined for sft_low and raw"
        config_file = f"SmolLM2-{args.model}-stream50b-{arm}-bfd.yaml"
    else:
        assert args.model == "135M", "wrapped recipes only exist for 135M"
        config_file = f"SmolLM2-135M-stream50b-{arm}.yaml"

    # Non-135M runs init from a separately staged architecture config so the 135M assets stay
    # intact; the tokenizer is shared across sizes (same vocab 49152). The `assets` training
    # channel points here (see channels wiring below).
    assets_subdir = {"1.7B": "assets-1p7b", "360M": "assets-360m"}.get(args.model, "assets")

    boto_sess = boto3.Session(region_name=AWS_REGION, profile_name=PROFILE)
    sm_sess = sagemaker.Session(boto_session=boto_sess, default_bucket=BUCKET)

    from urllib.parse import urlparse
    uri = urlparse(JSONL_S3_URI)
    manifest = json.loads(boto_sess.client("s3").get_object(
        Bucket=uri.netloc, Key=uri.path.strip("/") + "/manifest.json")["Body"].read())
    assert arm in manifest["arms"], manifest["arms"]

    import yaml
    text = (TRAINING_SCRIPTS / "recipes" / config_file).read_text()
    r = yaml.safe_load(text)
    assert "warmup_ratio" not in text and r["warmup_steps"] == 0.02
    assert r["save_total_limit"] is None and r["save_steps"] == 1000
    assert r["dp_size"] == NUM_GPUS * NUM_MACHINES and r["gradient_accumulation_steps"] == 1, \
        f"recipe dp_size={r['dp_size']} must equal 8*instances={NUM_GPUS * NUM_MACHINES}"
    if args.bfd:
        assert r["dataset_num_proc"] == 32, "bfd: num_proc=32 (64 OOM'd at seq 8192)"
        assert r["packing_strategy"] == "bfd", "bfd recipe must set packing_strategy=bfd"
        assert r["padding_free"] is True, "bfd needs padding_free=true for per-doc attention masking"
        assert r["max_seq_length"] == 8192, "bfd recipe uses max_seq_length=8192"
        if args.model == "135M":
            assert r["expected_parameters"] == 134515008
            assert r["gradient_checkpointing"] is False
            assert r["per_device_train_batch_size"] == 4, "135M bfd: pdb=4 (262144 global batch)"
        elif args.model == "360M":
            assert r["expected_parameters"] == 361821120, "SmolLM2-360M param count"
            assert r["gradient_checkpointing"] is True, "360M grad-ckpt at seq 8192 (cheap, safe)"
            assert r["per_device_train_batch_size"] == 8, "360M bfd: pdb=8"
        else:  # 1.7B
            assert r["expected_parameters"] == 1711376384, "SmolLM2-1.7B param count"
            assert r["gradient_checkpointing"] is True, "1.7B needs grad-ckpt at seq 8192"
            assert r["per_device_train_batch_size"] == 8, "1.7B bfd: pdb=8 (524288 global batch)"
    else:
        assert r["dataset_num_proc"] == 64, "wrapped: want fast tokenization (num_proc=64)"
        assert r["packing_strategy"] == "wrapped" and r["padding_free"] is False
        assert r["max_seq_length"] == 2048
        assert r["per_device_train_batch_size"] == 16, "want pdb=16 (better GPU util, ga=1)"
    # Global batch = seq * pdb * (gpus-per-node) * machines * ga. The PER-NODE target is 262144 for
    # 135M (pdb 4) and 524288 for 360M/1.7B (pdb 8); multi-node scales it by --instances (so a
    # 2-instance job has 2x the global batch of a 1-instance job — an intentional asymmetry when
    # the two arms run on different instance counts).
    global_batch = (r["max_seq_length"] * r["per_device_train_batch_size"]
                    * NUM_GPUS * NUM_MACHINES * r["gradient_accumulation_steps"])
    per_node_target = 262144 if args.model == "135M" else 524288
    target_batch = per_node_target * NUM_MACHINES
    assert global_batch == target_batch, f"global batch {global_batch} != target {target_batch}"
    assert r["expected_train_tokens"] == manifest["tokens"]["train"][arm] == EXPECTED_TOKENS[arm]
    print(f"Recipe checks passed for {arm} {args.model}{' [BFD]' if args.bfd else ''}: "
          f"global batch {global_batch} (seq {r['max_seq_length']} x pdb {r['per_device_train_batch_size']} "
          f"x {NUM_GPUS}gpu), grad_ckpt={r.get('gradient_checkpointing')}, "
          f"{EXPECTED_TOKENS[arm]} tokens, assets={assets_subdir}.")

    def set_pending_limit(params, **kwargs):
        if params.get("ResourceConfig", {}).get("TrainingPlanArn") == TRAINING_PLAN:
            params.setdefault("StoppingCondition", {})["MaxPendingTimeInSeconds"] = MAX_PENDING_SECONDS
    sm_sess.sagemaker_client.meta.events.register(
        "before-parameter-build.sagemaker.CreateTrainingJob", set_pending_limit,
        unique_id="pretrain-training-plan-pending-limit")

    source_dir = PROJECT_ROOT / "artifacts" / ("stream50b-source-" + str(uuid.uuid4()))
    source_dir.mkdir(parents=True)
    for name in ("pretrain.py", "training_utilities.py", "accelerate_sagemaker_train.sh"):
        shutil.copy2(TRAINING_SCRIPTS / name, source_dir / name)
    shutil.copytree(TRAINING_SCRIPTS / "accelerate", source_dir / "accelerate")
    (source_dir / "recipes").mkdir()
    shutil.copy2(TRAINING_SCRIPTS / "recipes" / config_file, source_dir / "recipes" / config_file)

    job_id = str(uuid.uuid4())
    if args.resume_from:
        # Continue writing into the SAME prefix we resume from, so the checkpoint
        # sequence (87000 -> 88000 -> ...) stays contiguous.
        ckpt_s3 = args.resume_from.rstrip("/")
        prefix = ckpt_s3.rsplit("/checkpoints", 1)[0]
        suffix = {"1.7B": "-1p7b", "360M": "-360m"}.get(args.model, "") + ("-bfd" if args.bfd else "")
        base_job = f"nova-training-smollm2-stream50b-{arm.replace('_','-')}{suffix}-resume"
    else:
        prefix = f"s3://{BUCKET}/instruction-pretraining/jsonl-runs/{job_id}"
        ckpt_s3 = prefix + "/checkpoints"
        suffix = {"1.7B": "-1p7b", "360M": "-360m"}.get(args.model, "") + ("-bfd" if args.bfd else "")
        base_job = f"nova-training-smollm2-stream50b-{arm.replace('_','-')}{suffix}"

    estimator = PyTorch(
        image_uri=TRAINING_IMAGE_URI, entry_point="accelerate_sagemaker_train.sh", source_dir=str(source_dir),
        instance_type=TRAINING_INSTANCE_TYPE, instance_count=NUM_MACHINES, training_plan=TRAINING_PLAN,
        role=ROLE, base_job_name=base_job, volume_size=500, py_version="py312", max_run=432000,
        checkpoint_s3_uri=ckpt_s3, checkpoint_local_path="/opt/ml/checkpoints",
        output_path=prefix + "/output",
        environment={"MLFLOW_EXPERIMENT_NAME": MLFLOW_EXPERIMENT_NAME,
                     "MLFLOW_TRACKING_URI": MLFLOW_TRACKING_ARN,
                     "MLFLOW_TAGS": json.dumps({"arm": arm, "dataset": "stream-50b-v1",
                                                "resumed_from": args.resume_from or "", "retain": "all",
                                                "packing": "bfd" if args.bfd else "wrapped",
                                                "model": args.model})},
        hyperparameters={"num_process": NUM_GPUS, "config": f"recipes/{config_file}",
                         "script": "pretrain.py", "job_id": job_id, "accelerate_config": "accelerate/zero2.yaml"},
        sagemaker_session=sm_sess, disable_profiler=True, debugger_hook_config=False,
    )
    channels = {"train": TrainingInput(JSONL_S3_URI + f"/{arm}/train", input_mode="File", distribution="FullyReplicated"),
                "assets": TrainingInput(JSONL_S3_URI + f"/{assets_subdir}", input_mode="File", distribution="FullyReplicated")}
    channels.update({f"eval_{a}": TrainingInput(JSONL_S3_URI + f"/{a}/validation", input_mode="File", distribution="FullyReplicated")
                     for a in manifest["arms"]})
    if args.resume_from:
        # pretrain.py reads resume checkpoints from the `chkpt` channel (/opt/ml/input/data/chkpt).
        channels["chkpt"] = TrainingInput(ckpt_s3, input_mode="File", distribution="FullyReplicated")

    estimator.fit(channels, wait=False)
    name = estimator.latest_training_job.name
    url = f"https://{AWS_REGION}.console.aws.amazon.com/sagemaker/home?region={AWS_REGION}#/jobs/{name}"
    receipt = PROJECT_ROOT / "artifacts" / (f"stream50b-{arm}-launch-" + str(uuid.uuid4())[:8] + ".json")
    receipt.write_text(json.dumps({"arm": arm, "job_name": name, "console_url": url,
                                   "checkpoints": ckpt_s3, "resumed_from": args.resume_from or None}, indent=2))
    print("JOB", name)
    print("CKPT_S3", ckpt_s3)
    print("RECEIPT", receipt)


if __name__ == "__main__":
    main()
