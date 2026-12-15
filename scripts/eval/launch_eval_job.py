"""Launch the Part B GPU batch eval as an on-demand SageMaker training job.

A 135M model needs only 1 GPU, so this runs on a single on-demand ml.g6.2xlarge (L4 24GB)
rather than the reserved p5en training plan (which is for the big training runs and is
often full). The job downloads both arms' full checkpoint prefixes + the three validation
renderings, reconstructs HF weights from DeepSpeed shards, and runs perplexity +
acquisition sweeps + lm-eval-harness. Results land in the job's output S3 prefix.

Usage:
  .venv-launch/bin/python scripts/eval/launch_eval_job.py [--instance ml.g6.2xlarge] [--smoke]
"""
import argparse
import json
import shutil
import sys
import uuid
from pathlib import Path

import boto3
import sagemaker
from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AWS_REGION = "us-west-2"
PROFILE = "530615869953"
ROLE = "arn:aws:iam::530615869953:role/training-nova-sagemaker-execution-role"
BUCKET = "training-nova-models-us-west-2"
# The TRAINING image (respects the SageMaker toolkit entrypoint and ships
# transformers/deepspeed). The vllm serving image must NOT be used here: it has an
# ENTRYPOINT that auto-launches a vLLM server and ignores the provided entry_point.
IMAGE = f"530615869953.dkr.ecr.{AWS_REGION}.amazonaws.com/nova-training-images:cu130-torch2141-py312-ubuntu22.04"

CORPUS = "s3://training-nova-models-us-west-2/instruction-pretraining/jsonl-corpora/3ae35c5a44525026c0c7bc2e886c0315556880fcdf59be104ea7f5938018e25c"
RAW_CKPTS = "s3://training-nova-models-us-west-2/instruction-pretraining/jsonl-runs/6455b976-2d0e-49df-967b-39edac17f9ed/checkpoints"
SFT_CKPTS = "s3://training-nova-models-us-west-2/instruction-pretraining/jsonl-runs/145ff8ba-c8d0-4e96-8cd5-c70e4a1e9ed1/checkpoints"

# Only these checkpoints have complete model.safetensors (the rest were clobbered by
# multi-node S3 sync). Downloading just these 4 (~1.3GB) instead of all 42 (~42GB) is
# the difference between a few-minute and a ~20-minute download on a g5/g6.
RAW_FINAL, SFT_FINAL = "checkpoint-10276", "checkpoint-10021"
KEEP = "checkpoint-10000"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--instance", default="ml.g6.2xlarge")
    ap.add_argument("--smoke", action="store_true", help="only a couple ckpts, no lm-eval")
    ap.add_argument("--skip-lm-eval", action="store_true")
    ap.add_argument("--lm-only", action="store_true",
                    help="skip the perplexity/probe sweep; run only lm-eval on the final checkpoints")
    args = ap.parse_args()

    boto_sess = boto3.Session(region_name=AWS_REGION, profile_name=PROFILE)
    sm_sess = sagemaker.Session(boto_session=boto_sess, default_bucket=BUCKET)

    # Stage source: entry shell + python + the instruction_pretraining package (probes/elemental).
    src = PROJECT_ROOT / "artifacts" / ("eval-source-" + str(uuid.uuid4()))
    (src / "src").mkdir(parents=True)
    for f in ("eval_entry.py", "eval_sagemaker_entry.sh"):
        shutil.copy2(PROJECT_ROOT / "scripts" / "eval" / f, src / f)
    shutil.copytree(PROJECT_ROOT / "src" / "instruction_pretraining", src / "src" / "instruction_pretraining")

    job_id = str(uuid.uuid4())[:8]
    out_prefix = f"s3://{BUCKET}/instruction-pretraining/eval-runs/{job_id}"

    hp = {}
    # Config via environment (NOT hyperparameters — see eval_entry.py).
    env = {"PYTHONUNBUFFERED": "1", "EVAL_KEEP_STEPS": "10000"}
    if args.smoke:
        env.update({"EVAL_TOY_PER_FAMILY": "8", "EVAL_ELEM_PER_FAMILY": "4",
                    "EVAL_PPL_DOCS": "16", "EVAL_SKIP_LM": "1"})
    elif args.lm_only:
        env["EVAL_SKIP_SWEEP"] = "1"  # perplexity+probe sweep already done; just run lm-eval
    elif args.skip_lm_eval:
        env["EVAL_SKIP_LM"] = "1"

    est = Estimator(
        image_uri=IMAGE, role=ROLE, entry_point="eval_sagemaker_entry.sh", source_dir=str(src),
        instance_type=args.instance, instance_count=1, volume_size=200, max_run=86400,
        base_job_name="nova-training-smollm2-eval", output_path=out_prefix + "/output",
        sagemaker_session=sm_sess, disable_profiler=True, debugger_hook_config=False,
        environment=env,
    )
    if args.lm_only:
        # lm-eval only needs the two FINAL checkpoints; skip step-10000 + validation channels.
        channels = {
            "raw_s10000": TrainingInput(f"{RAW_CKPTS}/{RAW_FINAL}", input_mode="File", distribution="FullyReplicated"),
            "raw_final": TrainingInput(f"{RAW_CKPTS}/{RAW_FINAL}", input_mode="File", distribution="FullyReplicated"),
            "sft_s10000": TrainingInput(f"{SFT_CKPTS}/{SFT_FINAL}", input_mode="File", distribution="FullyReplicated"),
            "sft_final": TrainingInput(f"{SFT_CKPTS}/{SFT_FINAL}", input_mode="File", distribution="FullyReplicated"),
        }
    else:
        channels = {
            # One channel per needed checkpoint -> each lands at
            # /opt/ml/input/data/<channel>/. eval_entry.py reassembles arm dirs from these.
            "raw_s10000": TrainingInput(f"{RAW_CKPTS}/{KEEP}", input_mode="File", distribution="FullyReplicated"),
        "raw_final": TrainingInput(f"{RAW_CKPTS}/{RAW_FINAL}", input_mode="File", distribution="FullyReplicated"),
        "sft_s10000": TrainingInput(f"{SFT_CKPTS}/{KEEP}", input_mode="File", distribution="FullyReplicated"),
        "sft_final": TrainingInput(f"{SFT_CKPTS}/{SFT_FINAL}", input_mode="File", distribution="FullyReplicated"),
        # Validation renderings only (no train data).
        "val_raw": TrainingInput(f"{CORPUS}/raw/validation", input_mode="File", distribution="FullyReplicated"),
        "val_sft_low": TrainingInput(f"{CORPUS}/sft_low/validation", input_mode="File", distribution="FullyReplicated"),
        "val_sft_high": TrainingInput(f"{CORPUS}/sft_high/validation", input_mode="File", distribution="FullyReplicated"),
    }
    est.fit(channels, wait=False)
    name = est.latest_training_job.name
    url = f"https://{AWS_REGION}.console.aws.amazon.com/sagemaker/home?region={AWS_REGION}#/jobs/{name}"
    receipt = {"job_name": name, "console_url": url, "output": out_prefix, "instance": args.instance}
    (PROJECT_ROOT / "artifacts" / f"eval-launch-{job_id}.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))
    print("EVAL_JOB", name)


if __name__ == "__main__":
    main()
