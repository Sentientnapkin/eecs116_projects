#!/usr/bin/env bash
set -euo pipefail
cd /data/backups/rganapa/Sebastian/eecs116_projects
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
nohup /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B research/stage2_depth_feature_eval/msckf/run_actual.py > research/stage2_depth_feature_eval/msckf/actual_run.log 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > research/stage2_depth_feature_eval/msckf/actual_pid.txt
/data/backups/rganapa/Sebastian/venv-teacher/bin/python - "$pid" <<'PY'
import json,sys,datetime
json.dump({'pid':int(sys.argv[1]),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'command':'venv-teacher python -B research/stage2_depth_feature_eval/msckf/run_actual.py','workers':1},open('research/stage2_depth_feature_eval/msckf/actual_launcher.json','w'),indent=2)
PY
echo "$pid"
