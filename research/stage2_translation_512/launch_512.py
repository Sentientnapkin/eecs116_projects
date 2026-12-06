#!/usr/bin/env python3
"""Lock-aware, bounded GPU7 launcher for the isolated 512/24 translation run."""
import fcntl,json,os,signal,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
PY='/data/backups/rganapa/Sebastian/venv-teacher/bin/python'
LOCK=Path('/tmp/vio_translation_full_gpu7.lock')
STATUS=HERE/'launcher_status.json'
MAX_TRAIN=4*60*60;MAX_WAIT=24*60*60

def stamp():return datetime.now(timezone.utc).isoformat()
def write(d):
 t=STATUS.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');os.replace(t,STATUS)
def gpu():
 try:
  p=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)
  row=next(x.strip() for x in p.stdout.splitlines() if x.strip().split(',')[0].strip()=='7')
  _,m,u=[x.strip() for x in row.split(',')];return int(m),int(u)
 except Exception as e:return None,str(e)
def main():
 d={'status':'waiting_for_gpu_lock','pid':os.getpid(),'started_utc':stamp(),'gpu_lock':str(LOCK),'training_scope':'balanced_512_train_24_val_translation_scaling','max_training_walltime_seconds':MAX_TRAIN,'checkpoint_best':str(HERE/'artifacts/checkpoint_best.pt'),'checkpoint_last':str(HERE/'artifacts/checkpoint_last.pt')};write(d)
 start=time.monotonic();LOCK.parent.mkdir(parents=True,exist_ok=True)
 with LOCK.open('a+') as lf:
  while True:
   if time.monotonic()-start>MAX_WAIT:
    d.update(status='blocked_gpu_wait_timeout',updated_utc=stamp());write(d);return 75
   try:fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:
    d.update(status='waiting_for_gpu_lock',updated_utc=stamp());write(d);time.sleep(30);continue
   mem,util=gpu()
   if mem is None or mem<40960 or util>10:
    fcntl.flock(lf,fcntl.LOCK_UN);d.update(status='waiting_for_gpu_idle',gpu7_free_mib=mem,gpu7_utilization_percent=util,updated_utc=stamp());write(d);time.sleep(30);continue
   break
  d.update(status='training',training_started_utc=stamp(),gpu7_free_mib=mem,gpu7_utilization_percent=util,updated_utc=stamp());write(d)
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='7',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
  log=(HERE/'worker.log').open('ab',buffering=0)
  child=subprocess.Popen([PY,str(HERE/'training.py'),'--config',str(HERE/'config.json')],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  d.update(child_pid=child.pid,updated_utc=stamp());write(d)
  try:rc=child.wait(timeout=MAX_TRAIN)
  except subprocess.TimeoutExpired:
   d.update(status='walltime_stop_requested',updated_utc=stamp());write(d);child.send_signal(signal.SIGTERM)
   try:rc=child.wait(timeout=120)
   except subprocess.TimeoutExpired:child.kill();rc=child.wait()
  log.close();d.update(status='finished' if rc==0 else ('walltime_reached' if d['status']=='walltime_stop_requested' else 'failed'),exit_code=rc,finished_utc=stamp(),updated_utc=stamp());write(d);return rc
if __name__=='__main__':raise SystemExit(main())
