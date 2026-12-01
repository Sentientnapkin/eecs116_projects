#!/usr/bin/env bash
set -euo pipefail
D=/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/rotation_learning
R=/data/backups/rganapa/Sebastian/eecs116_projects/research/round4_20261127/rotation_learning
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
OUT=/data/backups/rganapa/Sebastian/tmp/r4_rotation_labels_128
mkdir -p "$D" "$OUT"
"$PY" - "$PY" "$R/r4_rotation_labels.py" "$OUT" "$D/status.json" "$D/labels.log" <<'PY'
import json, os, subprocess, sys, time
py, script, out, status_path, log_path = sys.argv[1:]
cmd=[py,'-B',script,'--count','128','--out',out,'--status-file',status_path]
log=open(log_path,'ab',buffering=0)
p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
status={'status':'labels_running','pid':p.pid,'launched_unix':time.time(),'selected_target':128,
        'max_remote_range_bytes':1000000000,'per_archive_range_limit':7000000,
        'per_item_timeout_seconds':180,'label_job':'TRAIN-only, roster_version=3, max_two_per_scene',
        'training':'held pending strong-agent local relative-rotation oracle headroom gate'}
tmp=status_path+'.tmp'
with open(tmp,'w') as f: json.dump(status,f,indent=2);f.write('\n')
os.replace(tmp,status_path)
print(p.pid)
PY
