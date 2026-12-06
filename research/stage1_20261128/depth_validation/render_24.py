#!/usr/bin/env python3
"""Render missing local full-flight labels in small sequential GPU5 batches."""
import os,json,hashlib,subprocess,time,fcntl
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); GEN=Path('/data/backups/rganapa/Sebastian/gen3'); ST=ROOT/'research/stage1_20261128'; D=ST/'depth'; OUT=ST/'depth_validation'; KEEP=GEN/'out/keep'; LABELS=['s3v3va-ro-9300005','s3v3va-ro-9300009','s3v3va-ro-9300014','s3v3va-ro-9300016','s3v3va-ro-9300017','s3v3va-ro-9300021','s3v3va-ro-9300024','s3v3va-ro-9300030','s3v3va-wa-9300300','s3v3va-wa-9300305','s3v3va-wa-9300306','s3v3va-wa-9300313','s3v3va-wa-9300314','s3v3va-wa-9300316','s3v3va-wa-9300318','s3v3va-wa-9300321','s3v3va-fo-9300452','s3v3va-fo-9300457','s3v3va-fo-9300460','s3v3va-fo-9300463','s3v3va-fo-9300467','s3v3va-fo-9300472','s3v3va-fo-9300474','s3v3va-fo-9300477']
GPU_LOCK=Path('/tmp/stage1_20261128_gpu5.lock'); R=Path('/data/backups/rganapa/Sebastian'); I5=GEN/'research/i5'; STATUS=OUT/'render_status.json'
def atomic(o):
 p=STATUS.with_suffix('.json.tmp');p.write_text(json.dumps(o,indent=2)+'\n');p.replace(STATUS)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def gpu():
 p=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
 fields=p.stdout.strip().splitlines()[5].replace(' ','').split(',');return {'index':5,'memory_mib':int(fields[1]),'utilization_pct':int(fields[2])}
def main():
 gate=subprocess.run(['/data/backups/rganapa/Sebastian/venv-teacher/bin/python',str(ST/'storage/capacity_gate.py'),'check'],capture_output=True,text=True)
 if gate.returncode: raise RuntimeError('capacity gate failed '+gate.stdout+gate.stderr)
 records=[]
 for ep in LABELS:
  z=KEEP/(ep+'.zip'); out=D/'out'/(ep+'_depth320.npz')
  if not z.is_file(): raise FileNotFoundError('no local ZIP; downloads prohibited: '+str(z))
  records.append({'episode':ep,'zip':str(z),'zip_bytes':z.stat().st_size,'zip_sha256':sha(z),'npz':str(out),'existing_npz':out.is_file()})
 state={'status':'running','capacity_gate':gate.stdout.strip(),'gpu_policy':'GPU 5 only; check utilization/memory before and after acquiring flock; one scene at a time','labels':records,'completed':[],'current':None};atomic(state)
 for rec in records:
  ep=rec['episode']; dst=Path(rec['npz'])
  if dst.is_file():
   rec['npz_sha256']=sha(dst); rec['status']='existing_local_full_map';state['completed'].append(ep);atomic(state);continue
  while True:
   before=gpu()
   if before['memory_mib']>5000 or before['utilization_pct']>10:
    state['waiting_gpu5']=before;atomic(state);time.sleep(20);continue
   fd=os.open(GPU_LOCK,os.O_CREAT|os.O_RDWR,0o600)
   try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:
    os.close(fd);state['waiting_lock']=ep;atomic(state);time.sleep(20);continue
   try:
    inside=gpu()
    if inside['memory_mib']>5000 or inside['utilization_pct']>10:
     state['waiting_gpu5']=inside;atomic(state);time.sleep(20);continue
    state['current']=ep;state['gpu_before']=inside;atomic(state)
    env=os.environ.copy();env.update(CUDAARCHS='90',CONTA_CACHE=str(R/'gen/conta'),HYPERLUX_CACHE_DIR=str(ST/'s1depthbuilds/cache'),XDG_CACHE_HOME=str(R/'gen/xdg'),HF_HOME=str(R/'hf'),TMPDIR=str(I5/'tmp'),CUDA_VISIBLE_DEVICES='5',OMP_NUM_THREADS='2',PATH=str(R/'venv-sim11/bin')+':'+env.get('PATH',''))
    with (OUT/('render_'+ep+'.log')).open('ab') as log:
     subprocess.run([str(R/'venv-sim11/bin/python'),'-u',str(D/'render_full_depth.py'),str(rec['zip']),str(D/'out')],cwd=I5,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    probe=subprocess.run([str(R/'venv-sim11/bin/python'),'-c',"import numpy as np,sys; z=np.load(sys.argv[1]); d=z['depth']; v=z['valid']; assert d.shape==(1200,240,320) and np.array_equal(np.isfinite(d),v); print(d.shape,d.dtype,float(v.mean()))",str(dst)],capture_output=True,text=True,check=True,env=env)
    rec['npz_sha256']=sha(dst);rec['validation']=probe.stdout.strip();rec['status']='rendered_verified';state['completed'].append(ep);state['gpu_after']=gpu();state['current']=None;atomic(state)
   finally:
    fcntl.flock(fd,fcntl.LOCK_UN);os.close(fd)
   break
 state['status']='complete';state['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(state)
if __name__=='__main__':main()
