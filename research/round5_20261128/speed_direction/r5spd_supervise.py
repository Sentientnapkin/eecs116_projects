#!/usr/bin/env python3
"""Detached single-run supervisor; scores persist per episode for a later resume."""
import json, os, signal, subprocess, time
from pathlib import Path
G=Path('/data/backups/rganapa/Sebastian/gen3')
R=G/'research/round5_20261128/speed_direction'
PY='/data/backups/rganapa/Sebastian/venv-teacher/bin/python'
SCRIPT=Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/round5_20261128/speed_direction/r5spd_run.py')
def atomic(p,x):
 t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,indent=2)+'\n'); t.replace(p)
def main():
 R.mkdir(parents=True,exist_ok=True); lock=R/'RUNNING'; status=R/'status.json'
 if lock.exists():
  try: pid=int(lock.read_text().split()[0].split('=')[1]); os.kill(pid,0)
  except (ProcessLookupError,ValueError,IndexError): lock.unlink(missing_ok=True)
  else: raise SystemExit(f'active runner pid {pid}; status={status}')
 with (R/'supervisor.log').open('a') as log:
  log.write(f'launch {time.time()} supervisor_pid={os.getpid()}\n'); log.flush()
  p=subprocess.Popen([PY,'-B',str(SCRIPT)],cwd=R,start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
  atomic(R/'supervisor_status.json',{'pid':os.getpid(),'child_pid':p.pid,'started':time.time(),'timeout_seconds':86400,'status':'running'})
  try: rc=p.wait(timeout=86400)
  except subprocess.TimeoutExpired:
   os.killpg(p.pid,signal.SIGTERM)
   try: p.wait(timeout=20)
   except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL); p.wait()
   atomic(R/'supervisor_status.json',{'pid':os.getpid(),'child_pid':p.pid,'status':'timed_out','resumable':True,'finished':time.time()})
   raise SystemExit(124)
  st={'pid':os.getpid(),'child_pid':p.pid,'returncode':rc,'finished':time.time(),'status':'complete' if rc==0 else 'failed','resumable':rc!=0}
  atomic(R/'supervisor_status.json',st)
  if rc: raise SystemExit(rc)
if __name__=='__main__':main()
