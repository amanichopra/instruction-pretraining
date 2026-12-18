#!/usr/bin/env bash
# Single resumable driver for the whole learning-trajectory study.
#   1. 135M seed 0   (train A, B, C -> eval every snapshot)
#   2. 480M seed 0   (same, scripts/run_curriculum_large.sh)
#   3. 135M seed 1   (noise floor for cross-arm ordering)
# Every stage skips/resumes finished work, so after a crash or reboot just relaunch:
#   setsid nohup systemd-inhibit --what=sleep:idle bash scripts/curriculum_all.sh \
#     >> logs/curriculum_all.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
echo "$(date) == stage 1: 135M seed 0 =="
SEEDS=0 bash scripts/run_curriculum.sh >> logs/curriculum_pipeline.log 2>&1
echo "$(date) stage 1 rc=$?"
echo "$(date) == stage 2: 480M seed 0 =="
bash scripts/run_curriculum_large.sh >> logs/curriculum_480m_pipeline.log 2>&1
echo "$(date) stage 2 rc=$?"
echo "$(date) == stage 3: 135M seed 1 =="
SEEDS=1 bash scripts/run_curriculum.sh >> logs/curriculum_pipeline.log 2>&1
echo "$(date) stage 3 rc=$?"
echo "$(date) ALL DONE"
