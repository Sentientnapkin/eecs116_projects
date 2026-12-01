from pathlib import Path
import os,subprocess,json,datetime
here=Path(__file__).resolve().parent; root=here.parents[2]
log=(here/'actual_run.log').open('ab',buffering=0)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
p=subprocess.Popen(['bash',str(here/'run_pipeline.sh')],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
(here/'actual_pid.txt').write_text(str(p.pid)+'\n')
(here/'actual_launcher.json').write_text(json.dumps({'pid':p.pid,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'command':'bash run_pipeline.sh (build then evaluate)','workers':1,'detached':True},indent=2)+'\n')
print(p.pid)
