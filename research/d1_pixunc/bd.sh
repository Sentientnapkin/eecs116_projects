#!/bin/bash
# bd.sh POOL EVALDIR OUT : 8 shards
PY=/home/rganapa/miniforge3/envs/lerobot/bin/python
for i in 0 1 2 3 4 5 6 7; do SHARD=$i NSH=8 $PY build_data.py $1 $2 $3 > logs/bd.$(basename $3).$i.log 2>&1 & done; wait
