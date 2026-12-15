#!/bin/bash
# Poll the two stream-50b jobs (sft_low resume + raw fresh) on the nov14-16 plan.
# Reads the latest per-arm launch receipts so it auto-tracks whatever was last launched.
export AWS_PROFILE=530615869953
export AWS_DEFAULT_REGION=us-west-2
REGION=us-west-2
ART=/Users/I576044/Documents/Code/instruction-pretraining/artifacts

echo "===== $(date '+%Y-%m-%d %H:%M:%S %Z')  (us-west-2, plan nov14-16) ====="
aws sagemaker describe-training-plan --training-plan-name nova-training-rlexp-nov14-16 --region $REGION \
  --query '{Avail:AvailableInstanceCount,InUse:InUseInstanceCount,Total:TotalInstanceCount,End:EndTime}' --output json 2>&1 | tr -d '\n '; echo

for arm in sft_low raw; do
  RECEIPT=$(ls -t $ART/stream50b-${arm}-launch-*.json 2>/dev/null | head -1)
  [[ -z "$RECEIPT" ]] && { echo ">> $arm: no receipt"; continue; }
  J=$(python3 -c "import json;print(json.load(open('$RECEIPT'))['job_name'])" 2>/dev/null)
  CK=$(python3 -c "import json;print(json.load(open('$RECEIPT'))['checkpoints'])" 2>/dev/null)
  read -r STATUS SEC MSG < <(aws sagemaker describe-training-job --training-job-name "$J" --region $REGION \
    --query '[TrainingJobStatus,SecondaryStatus,SecondaryStatusTransitions[-1].StatusMessage]' --output text 2>&1 | tr '\t' ' ' | awk '{print $1, $2, substr($0, index($0,$3))}')
  echo ">> $arm ($J): $STATUS / $SEC"
  echo "   msg: $MSG"
  N=$(aws s3 ls "$CK/" --region $REGION 2>/dev/null | grep -c "checkpoint-")
  echo "   checkpoints at prefix: $N"
  if [[ "$SEC" == "Training" ]]; then
    STREAM=$(aws logs describe-log-streams --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name-prefix "$J/algo-1" --region $REGION --query 'logStreams[0].logStreamName' --output text 2>/dev/null)
    if [[ -n "$STREAM" && "$STREAM" != "None" ]]; then
      aws logs get-log-events --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name "$STREAM" --region $REGION --limit 400 --no-start-from-head \
        --query 'events[].message' --output text 2>&1 | tr '\t' '\n' | grep -iE "Resume checkpoint|FlashAttention 4 preflight|'loss'" | tail -3 | sed 's/^/     /'
    fi
  fi
  if [[ "$STATUS" == "Failed" || "$SEC" == "Failed" || "$STATUS" == "Stopped" ]]; then
    echo "   FAILURE REASON:"; aws sagemaker describe-training-job --training-job-name "$J" --region $REGION --query 'FailureReason' --output text 2>&1 | sed 's/^/     /'
    STREAM=$(aws logs describe-log-streams --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name-prefix "$J/algo-1" --region $REGION --query 'logStreams[0].logStreamName' --output text 2>/dev/null)
    [[ -n "$STREAM" && "$STREAM" != "None" ]] && aws logs get-log-events --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name "$STREAM" --region $REGION --limit 60 --no-start-from-head \
      --query 'events[].message' --output text 2>&1 | tr '\t' '\n' | grep -iE "error|traceback|exception|FlashAttention|preflight|valueerror|raise|exit code|token.*changed|NCCL|timeout|resume" | tail -40 | sed 's/^/     /'
  fi
done
