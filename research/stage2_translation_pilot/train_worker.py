#!/usr/bin/env python3
"""GPU7-only flocked worker; runs CPU real-batch smoke and queues if GPU unavailable."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent;LOCK=Path('/tmp/stage2_translation_pilot_gpu7.lock')

def atomic(p,x):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');os.replace(t,p)
def gpu():
 out=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
 r=out.splitlines()[7].split(',');return {'utilization_percent':int(r[1]),'memory_used_mib':int(r[2]),'memory_total_mib':int(r[3])}
def main():
 st={'status':'preflight','pid':os.getpid(),'gpu_policy':'GPU 7 only; nonblocking flock; utilization <10%, free memory >= 50 GiB; GPU5 excluded','updated_unix':time.time()};atomic(D/'launcher_status.json',st)
 lock=LOCK.open('a+')
 try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:
  st.update(status='gpu_lock_busy',queue_reason='another task holds GPU7 pilot lock',gpu=gpu());atomic(D/'launcher_status.json',st)
  subprocess.run(['/data/backups/rganapa/Sebastian/venv-teacher/bin/python','-B',str(D/'train_pilot.py'),'--smoke','--device','cpu'],check=True)
  st.update(status='queued_gpu_job_after_cpu_smoke',updated_unix=time.time());atomic(D/'launcher_status.json',st);return 0
 try:
  info=gpu();free=(info['memory_total_mib']-info['memory_used_mib'])
  if info['utilization_percent']>=10 or free<50*1024:
   st.update(status='gpu_busy_cpu_smoke_only',queue_reason='GPU7 preflight utilization/memory threshold not met',gpu=info);atomic(D/'launcher_status.json',st)
   subprocess.run(['/data/backups/rganapa/Sebastian/venv-teacher/bin/python','-B',str(D/'train_pilot.py'),'--smoke','--device','cpu'],check=True)
   st.update(status='queued_gpu_job_after_cpu_smoke',updated_unix=time.time());atomic(D/'launcher_status.json',st);return 0
  env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='7';env['OMP_NUM_THREADS']='1';env['OPENBLAS_NUM_THREADS']='1';env['MKL_NUM_THREADS']='1'
  st.update(status='running_gpu7',gpu_before=info,child_status='smoke_then_training');atomic(D/'launcher_status.json',st)
  proc=subprocess.Popen(['/data/backups/rganapa/Sebastian/venv-teacher/bin/python','-B',str(D/'train_pilot.py'),'--device','cuda'],cwd=str(D.parents[1]),env=env,stdin=subprocess.DEVNULL,stdout=open(D/'training.log','ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
  st.update(training_pid=proc.pid,started_unix=time.time());atomic(D/'launcher_status.json',st)
  rc=proc.wait()
  st.update(status='training_complete' if rc==0 else 'training_failed',exit_code=rc,updated_unix=time.time(),gpu_after=gpu());atomic(D/'launcher_status.json',st)
  return rc
 finally:
  fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
if __name__=='__main__':raise SystemExit(main())
