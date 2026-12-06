import os,subprocess,fcntl,json,time,pathlib
r=pathlib.Path(__file__).resolve().parent
s=pathlib.Path('/data/backups/rganapa/Sebastian');py=str(s/'venv-sim11/bin/python');gate=s/'eecs116_projects/research/stage1_20261128/storage/capacity_gate.py'
def status(**d):
 p=r/'launcher_status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
status(status='waiting_gpu5',pid=os.getpid())
f=open('/tmp/stage1_20261128_gpu5.lock','a+')
while True:
 try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:time.sleep(30);continue
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 row=next([int(x.strip()) for x in line.split(',')] for line in raw.splitlines() if int(line.split(',')[0])==5)
 if row[1]<5000 and row[2]<10:break
 fcntl.flock(f,fcntl.LOCK_UN);time.sleep(30)
name='stage2_depth_training_smoke'
subprocess.run([str(s/'venv-teacher/bin/python'),str(gate),'reserve',name,'268435456'],check=True,stdout=subprocess.DEVNULL)
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='5',CUDAARCHS='90',CONTA_CACHE=str(s/'gen/conta'),HYPERLUX_CACHE_DIR=str(s/'eecs116_projects/research/stage1_20261128/s1depthbuilds/cache'),XDG_CACHE_HOME=str(s/'gen/xdg'),HF_HOME=str(s/'hf'),OMP_NUM_THREADS='2',PATH=str(s/'venv-sim11/bin')+':'+env.get('PATH',''))
try:
 status(status='rendering_one_training_flight',pid=os.getpid())
 with open(r/'prepare.log','ab') as log:
  result=subprocess.run([py,'-u',str(r/'prepare_depth.py'),'--limit','1'],stdout=log,stderr=subprocess.STDOUT,env=env)
 status(status='complete' if result.returncode==0 else 'failed',returncode=result.returncode,pid=os.getpid())
finally:
 subprocess.run([str(s/'venv-teacher/bin/python'),str(gate),'release',name],stdout=subprocess.DEVNULL)
 fcntl.flock(f,fcntl.LOCK_UN);f.close()
