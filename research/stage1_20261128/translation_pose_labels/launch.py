#!/usr/bin/env python3
"""Start the bounded metadata fetch/materialization as a detached child."""
import json, os, subprocess, sys, time
from pathlib import Path
D=Path(__file__).resolve().parent
py='/data/backups/rganapa/Sebastian/venv-teacher/bin/python'
log=open(D/'build.log','ab',buffering=0)
p=subprocess.Popen([py,'-B',str(D/'build_labels.py')],stdin=subprocess.DEVNULL,
    stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
status={'status':'running','pid':p.pid,'started_unix':time.time(),
    'reservation':'stage1_translation_pose_labels:268435456 bytes',
    'max_remote_range_bytes':21000000,'max_materialized_bytes':100000000}
t=D/'status.json.tmp';t.write_text(json.dumps(status,indent=2)+'\n');os.replace(t,D/'status.json')
print(p.pid)
