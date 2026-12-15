#!/bin/bash
set -e

# Default values
NUM_GPUS=$SM_NUM_GPUS
CONFIG_PATH=""
TRAINING_SCRIPT=""
JOB_ID=""
ACCELERATE_CONFIG="accelerate/zero3.yaml" # default; override with --accelerate_config (e.g. accelerate/zero2.yaml for small models)
NUM_INSTANCES=$(echo "$SM_HOSTS" | jq length)
MACHINE_RANK=$(echo "$SM_HOSTS" | jq -r --arg h "$SM_CURRENT_HOST" 'index($h)')
TOTAL_NUM_GPUS=$((NUM_INSTANCES * NUM_GPUS))
MASTER_HOST=$(python -c 'import os, json; print(json.loads(os.environ["SM_HOSTS"])[0])')
MAIN_PROCESS_IP=$(getent hosts "$MASTER_HOST" | awk '{print $1}' | head -n1)
MAIN_PROCESS_PORT="29500"


# Parse named arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    --num_process)
      NUM_GPUS="$2" # TODO: Remove this named arg, as it's already set above by $SM_NUM_GPUS
      shift 2
      ;;
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    --script)
      TRAINING_SCRIPT="$2"
      shift 2
      ;;
    --job_id)
      JOB_ID="$2"
      shift 2
      ;;
    --accelerate_config)
      ACCELERATE_CONFIG="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      echo "Usage: ./accelerate_sagemaker_train.sh --num_process <NUM_GPUS> --config <CONFIG_YAML> --script <PYTHON_SCRIPT> --job_id <JOB_ID> [--accelerate_config <ACCELERATE_YAML>]"
      exit 1
      ;;
  esac
done

# Recompute after --num_process overrides SM_NUM_GPUS.
TOTAL_NUM_GPUS=$((NUM_INSTANCES * NUM_GPUS))

# Validate inputs
if [[ -z "$NUM_GPUS" || -z "$CONFIG_PATH" || -z "$TRAINING_SCRIPT" || -z "$JOB_ID" ]]; then
  echo "Error: --num_process, --config, --script, and --job_id are required."
  echo "Usage: ./accelerate_sagemaker_train.sh --num_process <NUM_GPUS> --config <CONFIG_YAML> --script <PYTHON_SCRIPT> --job_id <JOB_ID>"
  exit 1
fi

if [[ ! -f "$TRAINING_SCRIPT" ]]; then
  echo "Error: training script '$TRAINING_SCRIPT' not found."
  exit 1
fi

echo "Configuring environment variables..."

# Route all Hugging Face caching and system temp files to the large /tmp volume
export HF_HOME="/tmp/hf_cache"
export HF_DATASETS_CACHE="/tmp/hf_cache/datasets"
export TMPDIR="/tmp/hf_cache"
export TRITON_CACHE_DIR="/tmp/triton_cache"
export PYTHON_TRITON_CACHE_PATH="/tmp/triton_cache"

export FI_EFA_FORK_SAFE=1 # Enable fork support for EFA. This is only needed on p5 instances, may affect performance on other instances

# Ensure the directories actually exist before HF tries to write to them
mkdir -p "$HF_DATASETS_CACHE"
mkdir -p "$TRITON_CACHE_DIR"

# Uncomment the below lines if you need more logging to debug NCCL timeouts, these will explode CloudWatch logs so be careful about setting these in productive training jobs
# export NCCL_DEBUG=INFO
# export TORCH_DISTRIBUTED_DEBUG=DETAIL
# export NCCL_DEBUG_SUBSYS=NET,COLL,ENV
# export TORCH_NCCL_TRACE_BUFFER_SIZE=2000000

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" # dynamic memory allocation, helps prevent memory fragmentation

# Log NCCL distributed params
echo "MAIN PROCESS IP ADDRESS: '$MAIN_PROCESS_IP'"
echo "MAIN PROCESS PORT: '$MAIN_PROCESS_PORT'"
echo "MACHINE RANK: '$MACHINE_RANK'"
echo "NCCL TIMEOUT: '$NCCL_TIMEOUT'"
echo "TORCH NCCL HEARTBEAT TIMEOUT SEC: '$TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC'"

# Display disk usage metrics to confirm EBS volume is mounted at /opt/ml
echo "Disk usage before training:"
df -h
echo "Contents of /opt/ml:"
ls -lah /opt/ml

# Launch training with Accelerate + DeepSpeed
echo "Launching script '$TRAINING_SCRIPT' with config '$CONFIG_PATH' (accelerate: $ACCELERATE_CONFIG) on $TOTAL_NUM_GPUS GPUs on $NUM_INSTANCES instances."
accelerate launch \
  --config_file "$ACCELERATE_CONFIG" \
  --num_processes "$TOTAL_NUM_GPUS" \
  --num_machines "$NUM_INSTANCES" \
  --machine_rank "$MACHINE_RANK" \
  --main_process_port "$MAIN_PROCESS_PORT" \
  --main_process_ip "$MAIN_PROCESS_IP" \
  "$TRAINING_SCRIPT" \
  --config "$CONFIG_PATH" \
  --job_id "$JOB_ID"
