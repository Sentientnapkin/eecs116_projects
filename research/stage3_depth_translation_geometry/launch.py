#!/usr/bin/env python3
"""Detached, resumable launcher for the bounded standalone geometry run."""
import json, os, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
PY=Path('/data/backups/rganapa/Sebastian/venv-teacher/bin/python')
status=HERE/'launcher.json';log=HERE/'run.log'; lock=HERE/'run.lock'
if status.exists():
    old=json.loads(status.read_text())
    pid=int(old.get('pid',-1))
    if pid>0:
        try:os.kill(pid,0)
        except ProcessLookupError:pass
        else:
            print(json.dumps({'status':'already_running','pid':pid}));raise SystemExit(0)
fd=os.open(lock,os.O_CREAT|os.O_RDWR,0o664)
try:
    import fcntl
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:
    print(json.dumps({'status':'lock_held'}));raise SystemExit(0)
out=log.open('ab',buffering=0)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
p=subprocess.Popen([str(PY),'-u',str(HERE/'prototype.py'),'--resume','--limit','60'],cwd=str(HERE),env=env,
    stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
status.write_text(json.dumps({'status':'running','pid':p.pid,'started_unix':time.time(),'command':[str(PY),'-u',str(HERE/'prototype.py'),'--resume','--limit','60']},indent=2)+'\n')
print(json.dumps({'status':'started','pid':p.pid,'log':str(log)}))
