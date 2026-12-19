#!/usr/bin/env bash
# Start experiment 04 at a set time, and only once the GPU power cap is in place.
#   bash scripts/exp04_start_at.sh "12:00"
set -uo pipefail
cd "$(dirname "$0")/.."
AT=${1:-12:00}; MAX_W=${MAX_W:-150}
target=$(date -d "today $AT" +%s); now=$(date +%s)
[ "$target" -le "$now" ] || { echo "$(date) sleeping until $AT"; sleep $((target - now)); }
while true; do
  w=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1 | cut -d. -f1)
  [ "$w" -le "$MAX_W" ] && break
  echo "$(date) power limit ${w} W > ${MAX_W} W; waiting (run: sudo nvidia-smi -pl ${MAX_W})"; sleep 300
done
echo "$(date) cap ${w} W ok; GPU apps now:"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
exec systemd-inhibit --what=sleep:idle bash scripts/exp04_all.sh
