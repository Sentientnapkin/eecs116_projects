#!/bin/bash
# launch_vi.sh TAG REP "GPUS" PPG [env assigned by caller]  : runs run_vi.py on pool61 split round-robin
H=/data/backups/rganapa/Sebastian/eecs116_projects/research/h1_dpvo_vi; C=/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling
. /data/backups/rganapa/Sebastian/c0_venv/bin/activate; . $C/ext/env.sh
export PYTHONPATH=$C/ext/dpvo TMPDIR=/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TAG=$1; REP=$2; GP=($3); PP=${4:-3}
FL=($(python3 -c "import json;d=json.load(open('$C/flights.json'));print(' '.join(d['room']+d['w13']+d['rest26']))"))
NP=$(( ${#GP[@]} * PP )); pids=()
for ((p=0;p<NP;p++)); do
  g=${GP[$((p % ${#GP[@]}))]}; mine=(); for ((i=p;i<${#FL[@]};i+=NP)); do mine+=(${FL[$i]}); done
  CUDA_VISIBLE_DEVICES=$g python $H/run_vi.py $TAG $REP "${mine[@]}" > $H/logs/vi_${TAG}_${REP}_$p.log 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"; touch $H/done/vi_${TAG}_$REP
