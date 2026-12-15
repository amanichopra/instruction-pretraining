#!/bin/bash
# Poll the stream-50b sft_low job (us-west-2 B200) + checkpoint retention.
export AWS_PROFILE=530615869953
export AWS_DEFAULT_REGION=us-west-2
REGION=us-west-2
# Read the latest launch receipt so this auto-tracks the most recent (re)launch.
RECEIPT=$(ls -t /Users/I576044/Documents/Code/instruction-pretraining/artifacts/pretrain-stream50b-launch-*.json 2>/dev/null | head -1)
J=$(python3 -c "import json; print(json.load(open('$RECEIPT'))['job_name'])" 2>/dev/null)
CKPREF=$(python3 -c "import json; print(json.load(open('$RECEIPT'))['checkpoints'])" 2>/dev/null)

echo "===== $(date '+%Y-%m-%d %H:%M:%S %Z')  (us-west-2) ====="
aws sagemaker describe-training-plan --training-plan-name nova-training-rlexp-nov13 --region $REGION \
  --query '{Avail:AvailableInstanceCount,InUse:InUseInstanceCount,Total:TotalInstanceCount,End:EndTime}' --output json 2>&1 | tr -d '\n '; echo

read -r STATUS SEC MSG < <(aws sagemaker describe-training-job --training-job-name "$J" --region $REGION \
  --query '[TrainingJobStatus,SecondaryStatus,SecondaryStatusTransitions[-1].StatusMessage]' --output text 2>&1 | tr '\t' ' ' | awk '{print $1, $2, substr($0, index($0,$3))}')
echo ">> stream50b-sft_low : $STATUS / $SEC"
echo "   msg: $MSG"
if [[ -n "$CKPREF" ]]; then
  N=$(aws s3 ls "$CKPREF/" --region $REGION 2>/dev/null | grep -c "checkpoint-")
  echo "   checkpoints retained: $N"
fi
if [[ "$SEC" == "Training" ]]; then
  STREAM=$(aws logs describe-log-streams --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name-prefix "$J/algo-1" --region $REGION --query 'logStreams[0].logStreamName' --output text 2>/dev/null)
  if [[ -n "$STREAM" && "$STREAM" != "None" ]]; then
    echo "   --- latest loss / FA4 preflight ---"
    aws logs get-log-events --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name "$STREAM" --region $REGION --limit 400 --no-start-from-head \
      --query 'events[].message' --output text 2>&1 | tr '\t' '\n' | grep -iE "FlashAttention 4 preflight|'loss'" | tail -3 | sed 's/^/     /'
  fi
fi
if [[ "$STATUS" == "Failed" || "$SEC" == "Failed" || "$STATUS" == "Stopped" ]]; then
  echo "   FAILURE REASON:"
  aws sagemaker describe-training-job --training-job-name "$J" --region $REGION --query 'FailureReason' --output text 2>&1 | sed 's/^/     /'
  STREAM=$(aws logs describe-log-streams --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name-prefix "$J/algo-1" --region $REGION --query 'logStreams[0].logStreamName' --output text 2>/dev/null)
  [[ -n "$STREAM" && "$STREAM" != "None" ]] && aws logs get-log-events --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name "$STREAM" --region $REGION --limit 60 --no-start-from-head \
    --query 'events[].message' --output text 2>&1 | tr '\t' '\n' | grep -iE "error|traceback|exception|FlashAttention|preflight|valueerror|raise|exit code|token.*changed|CUDA|Blackwell" | tail -40 | sed 's/^/     /'
fi
