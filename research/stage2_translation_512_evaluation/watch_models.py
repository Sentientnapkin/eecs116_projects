#!/usr/bin/env python3
"""Detached bounded watcher: evaluate 512 then full, serial CPU-only."""
import datetime,json,os,subprocess,sys,time,fcntl
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');os.replace(tmp,path)
def sha(path):
 import hashlib
 return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
 cfgp=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'evaluation_config.json';cfg=json.loads(cfgp.read_text());py=cfg['python'];watch=cfg['watch']; status_path=HERE/'artifacts/watcher_status.json'; HERE.joinpath('artifacts').mkdir(parents=True,exist_ok=True)
 lock=(HERE/'artifacts'/'watcher.lock').open('a+')
 try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError: print('evaluation watcher already active',flush=True); return 3
 status={'status':'running','started_utc':utc(),'config_sha256':sha(cfgp),'models':{},'constraints':{'device':'cpu','max_cpu_threads':watch['max_cpu_threads'],'fusion_workers':watch['fusion_workers'],'max_new_artifact_bytes':watch['max_artifact_bytes'],'training_gpu_used_by_evaluation':False,'server_or_test745':False}}
 atomic(status_path,status)
 env=os.environ.copy();env.update(OMP_NUM_THREADS=str(min(2,watch['max_cpu_threads'])),MKL_NUM_THREADS=str(min(2,watch['max_cpu_threads'])),OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS=str(min(2,watch['max_cpu_threads'])),CUDA_VISIBLE_DEVICES='')
 for name,spec in cfg['models'].items():
  model_status=ROOT/spec['training_status'];checkpoint=ROOT/spec['checkpoint'];deadline=time.monotonic()+int(watch['max_wait_seconds_per_model'])
  status['models'][name]={'status':'waiting_for_training_complete','training_status_path':str(model_status),'checkpoint_path':str(checkpoint),'started_utc':utc()};atomic(status_path,status)
  hash_mismatch_count=0
  while time.monotonic()<deadline:
   try:train=json.loads(model_status.read_text())
   except Exception:train={}
   epoch=int(train.get('epoch_completed',train.get('epoch',0)) or 0); stage=train.get('status','missing')
   status['models'][name].update(last_training_status=stage,last_epoch=epoch,last_poll_utc=utc());atomic(status_path,status)
   if stage=='training_complete':
    if epoch!=200:raise RuntimeError(f'{name}: training_complete with epoch_completed={epoch}, expected 200')
    expected=train.get('best_checkpoint_sha256')
    if not expected:raise RuntimeError(f'{name}: final best checkpoint hash missing')
    if checkpoint.is_file():
     if sha(checkpoint)==expected:break
     hash_mismatch_count+=1
     status['models'][name].update(status='checkpoint_hash_mismatch_retry',hash_mismatch_count=hash_mismatch_count,expected_checkpoint_sha256=expected,observed_checkpoint_sha256=sha(checkpoint),last_poll_utc=utc());atomic(status_path,status)
     if hash_mismatch_count>=3:raise RuntimeError(f'{name}: best checkpoint hash mismatch persisted for three polls')
   time.sleep(max(10,int(watch['poll_seconds'])))
  else:
   status['models'][name].update(status='timed_out_waiting_for_training_complete',finished_utc=utc());status.update(status='timed_out',finished_utc=utc());atomic(status_path,status);return 2
  out=HERE/'artifacts'/name;recpath=out/'evaluation_receipt.json'
  valid=False
  try:
   rec=json.loads(recpath.read_text());valid=rec.get('complete') is True and rec.get('checkpoint_sha256')==expected
  except Exception:pass
  if valid:
   status['models'][name].update(status='complete',checkpoint_sha256=expected,evaluation_receipt=str(recpath),resumed_from_receipt=True,completed_utc=utc());atomic(status_path,status)
  else:
   succeeded=False; errors=[]
   for attempt in range(1,4):
    status['models'][name].update(status='evaluating',attempt=attempt,phase='predict-original24-cal24-score-fusion',started_attempt_utc=utc());atomic(status_path,status)
    log=out/f'evaluation_attempt_{attempt}.log';out.mkdir(parents=True,exist_ok=True)
    try:
     with log.open('w') as f:subprocess.run([py,str(HERE/'evaluate_one_model.py'),'--model',name,'--config',str(cfgp)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=21600)
     rec=json.loads(recpath.read_text())
     if not rec.get('complete') or rec.get('checkpoint_sha256')!=expected:raise RuntimeError('evaluation receipt/checkpoint linkage invalid')
     succeeded=True;break
    except Exception as e:
     errors.append({'attempt':attempt,'error':str(e),'log':str(log),'utc':utc()});status['models'][name].update(status='retrying_evaluation',last_error=str(e),attempt=attempt);atomic(status_path,status)
     if attempt<3:time.sleep(120)
   if not succeeded:
    status['models'][name].update(status='failed',errors=errors,finished_utc=utc());status.update(status='failed',failed_model=name,finished_utc=utc());atomic(status_path,status);return 1
   status['models'][name].update(status='complete',checkpoint_sha256=expected,evaluation_receipt=str(recpath),resumed_from_receipt=False,completed_utc=utc());atomic(status_path,status)
  with (HERE/'artifacts'/'comparison.log').open('w') as f:
   subprocess.run([py,str(HERE/'write_comparison.py')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
  status['comparison_path']=str(HERE/'artifacts/cross_model_comparison.json');atomic(status_path,status)
 status.update(status='complete',finished_utc=utc(),models={k:{**v,'status':'complete'} for k,v in status['models'].items()});atomic(status_path,status);return 0
if __name__=='__main__':
 try: raise SystemExit(main())
 except Exception as e:
  p=HERE/'artifacts/watcher_status.json'
  try:
   d=json.loads(p.read_text()) if p.exists() else {};d.update(status='failed',failed_utc=utc(),error=repr(e));atomic(p,d)
  except Exception:pass
  raise
