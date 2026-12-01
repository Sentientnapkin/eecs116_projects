#!/usr/bin/env bash
set -euo pipefail
D=/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/rotation_learning
R=/data/backups/rganapa/Sebastian/eecs116_projects/research/round4_20261127/rotation_learning
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
mkdir -p "$D"
"$PY" - "$PY" "$R/r4_rotation_supervisor.py" "$D/supervisor.log" "$D/supervisor.pid" <<'PY'
import os,subprocess,sys,time,json
py,script,logp,pidp=sys.argv[1:]
with open(logp,'ab',buffering=0) as log:
 p=subprocess.Popen([py,'-B',script],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
with open(pidp,'w') as f:f.write(str(p.pid)+'\n')
print(p.pid)
PY
