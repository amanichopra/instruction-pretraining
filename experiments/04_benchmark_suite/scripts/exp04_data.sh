#!/usr/bin/env bash
# Chinchilla-scale data for experiment 04 (CPU only): 24 train shards (0-23) -> data/tokens24/.
# Validation stays data/tokens/*.val.bin (shard 2732, disjoint). Each step is skipped when done.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/ansh/miniforge3/bin/python3}
O=data/tokens24; mkdir -p $O
SHARDS=$(for i in $(seq 0 23); do printf "data/raw/train-%05d-of-02755.parquet " $i; done)
for arm in pretrain sft; do
  [ -f $O/$arm.train.meta.json ] || nice -n 10 $PY src/data/prepare_data.py --arm $arm --shards $SHARDS --out-dir $O --split train --workers 5
done
[ -f $O/ipt.train.meta.json ] || nice -n 10 $PY src/data/prepare_exp04.py ipt --out $O/ipt.train --n-shards 24 --workers 4
[ -f $O/mix.train.meta.json ] || nice -n 10 $PY src/data/prepare_exp04.py mix --out $O/mix.train --blocks 2700000
echo "DATA DONE $(date)"
