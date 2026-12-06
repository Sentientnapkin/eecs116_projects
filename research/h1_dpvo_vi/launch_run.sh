#!/bin/bash
# launch_run.sh TAG CKPT HEADS GYRO DROP "GPUS" PROCS_PER_GPU   -> splits pool61 flights round-robin; touches done/run_TAG when all procs end
H=/data/backups/rganapa/Sebastian/eecs116_projects/research/h1_dpvo_vi; C=/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling
. /data/backups/rganapa/Sebastian/c0_venv/bin/activate; . $C/ext/env.sh
export PYTHONPATH=$C/ext/dpvo TMPDIR=/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TAG=$1; CK=$2; HE=$3; GY=$4; DR=$5; GP=($6); PP=${7:-2}
FL=($(python3 - <<PY
import json;d=json.load(open("$C/flights.json"));print(' '.join(d['room']+d['w13']+d['rest26']))
PY
))
NP=$(( ${#GP[@]} * PP )); pids=()
for ((p=0;p<NP;p++)); do
  g=${GP[$((p % ${#GP[@]}))]}; mine=(); for ((i=p;i<${#FL[@]};i+=NP)); do mine+=(${FL[$i]}); done
  CUDA_VISIBLE_DEVICES=$g python $H/run_h1.py $TAG $CK $HE $GY $DR "${mine[@]}" > $H/logs/run_${TAG}_$p.log 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"; touch $H/done/run_$TAG
