#!/usr/bin/env python3
"""Start the flocked GPU7 training worker detached with durable PID/status."""
import json,os,subprocess,time
from pathlib import Path
D=Path(__file__).resolve().parent
log=open(D/'worker.log','ab',buffering=0)
p=subprocess.Popen(['/data/backups/rganapa/Sebastian/venv-teacher/bin/python','-B',str(D/'train_worker.py')],cwd=str(D.parents[1]),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
st={'status':'worker_started','pid':p.pid,'started_unix':time.time(),'gpu_policy':'GPU7 flocked, preflight thresholds; CPU real-batch smoke if not available','max_epochs_per_learned_arm':20,'time_budget_seconds':7200}
t=D/'launcher_status.json.tmp';t.write_text(json.dumps(st,indent=2)+'\n');os.replace(t,D/'launcher_status.json');print(p.pid)
