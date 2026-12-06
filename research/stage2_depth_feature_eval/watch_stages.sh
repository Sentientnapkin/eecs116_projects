#!/usr/bin/env bash
set -euo pipefail
cd /data/backups/rganapa/Sebastian/eecs116_projects
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
eval_stage() { "$PY" research/stage2_depth_feature_eval/evaluate.py --checkpoint "research/stage2_depth_full/artifacts/$1/checkpoint_best.pt" --stage "$1" >> "research/stage2_depth_feature_eval/$1_watch.log" 2>&1; }
gate_done() { "$PY" - "$1" <<'PY'
import json,sys
s=json.load(open('research/stage2_depth_full/pipeline_status.json'))
g=s.get('phases',{}).get('train_'+sys.argv[1]+'_gate',{})
raise SystemExit(0 if g.get('status')=='passed' else 1)
PY
}
# Initial VAL render may be in progress; wait for all eight fixed assets before publishing full-stage metrics.
while :; do
  n=$("$PY" - <<'PY'
import json,os
m=json.load(open('research/stage2_depth_full/dataset_manifest_bootstrap.json'))
print(sum(os.path.exists(r['path']) for r in m['splits']['val']))
PY
)
  if [ "$n" -ge 8 ] && gate_done bootstrap; then eval_stage bootstrap; break; fi
  sleep 300
done
for stage in expanded full; do
  while :; do
    if [ -f "research/stage2_depth_full/artifacts/$stage/checkpoint_best.pt" ] && gate_done "$stage"; then
      eval_stage "$stage"; break
    fi
    sleep 300
  done
done
date -u +%FT%TZ > research/stage2_depth_feature_eval/watcher_complete.txt
