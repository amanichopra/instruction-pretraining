#!/bin/bash
# Poll the ap-south-1 B200 re-run jobs + checkpoint retention. Job names are read from the
# latest pretrain-apsouth-launch-*.json receipt (or pass names as args).
export AWS_PROFILE=530615869953
export AWS_DEFAULT_REGION=ap-south-1
REGION=ap-south-1

RECEIPT=$(ls -t /Users/I576044/Documents/Code/instruction-pretraining/artifacts/pretrain-apsouth-launch-*.json 2>/dev/null | head -1)
if [[ -n "$RECEIPT" ]]; then
  JOBS=($(python3 -c "import json,sys; d=json.load(open('$RECEIPT')); print(' '.join(j['job_name'] for j in d['jobs'].values()))"))
fi
[[ ${#JOBS[@]} -eq 0 ]] && JOBS=("$@")

echo "===== $(date '+%Y-%m-%d %H:%M:%S %Z')  (ap-south-1) ====="
aws sagemaker describe-training-plan --training-plan-name training-nova-aribav53 --region $REGION \
  --query '{Avail:AvailableInstanceCount,InUse:InUseInstanceCount,Total:TotalInstanceCount,End:EndTime}' --output json 2>&1 | tr -d '\n '; echo

for J in "${JOBS[@]}"; do
  read -r STATUS SEC MSG < <(aws sagemaker describe-training-job --training-job-name "$J" --region $REGION \
    --query '[TrainingJobStatus,SecondaryStatus,SecondaryStatusTransitions[-1].StatusMessage]' --output text 2>&1 | tr '\t' ' ' | awk '{print $1, $2, substr($0, index($0,$3))}')
  SHORT="${J##nova-training-smollm2-pretrain-}"
  echo ">> $SHORT : $STATUS / $SEC"
  echo "   msg: $MSG"
  # checkpoint retention check: count checkpoints in this job's S3 prefix
  if [[ -n "$RECEIPT" ]]; then
    CKPREF=$(python3 -c "import json; d=json.load(open('$RECEIPT'));
import sys
for j in d['jobs'].values():
    if j['job_name']=='$J': print(j['checkpoints'])" 2>/dev/null)
    if [[ -n "$CKPREF" ]]; then
      N=$(aws s3 ls "$CKPREF/" --region $REGION 2>/dev/null | grep -c "checkpoint-")
      echo "   checkpoints retained: $N"
    fi
  fi
  if [[ "$STATUS" == "Failed" || "$SEC" == "Failed" || "$STATUS" == "Stopping" || "$STATUS" == "Stopped" ]]; then
    echo "   FAILURE REASON:"
    aws sagemaker describe-training-job --training-job-name "$J" --region $REGION --query 'FailureReason' --output text 2>&1 | sed 's/^/     /'
    STREAM=$(aws logs describe-log-streams --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name-prefix "$J/algo-1" --region $REGION --query 'logStreams[0].logStreamName' --output text 2>/dev/null)
    if [[ -n "$STREAM" && "$STREAM" != "None" ]]; then
      aws logs get-log-events --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name "$STREAM" --region $REGION --limit 60 --no-start-from-head \
        --query 'events[].message' --output text 2>&1 | tr '\t' '\n' | grep -iE "error|traceback|exception|FlashAttention|preflight|valueerror|raise|exit code|unknown arg|CUDA|Blackwell|sm_" | tail -40 | sed 's/^/     /'
    fi
  fi
done
