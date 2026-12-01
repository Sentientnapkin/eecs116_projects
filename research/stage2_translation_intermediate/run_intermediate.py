#!/usr/bin/env python3
"""Lock-aware bounded launcher for intermediate translation training."""
import fcntl, json, os, signal, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
PY='/data/backups/rganapa/Sebastian/venv-teacher/bin/python'
TRAIN=HERE/'training.py'; CONFIG=HERE/'config.json'
LOCK=Path('/tmp/vio_translation_full_gpu7.lock')
STATUS=HERE/'launcher_status.json'
MAX_TRAIN_SECONDS=4*60*60
MAX_WAIT_SECONDS=24*60*60

def stamp(): return datetime.now(timezone.utc).isoformat()
def write(obj):
    tmp=STATUS.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)+'\n'); os.replace(tmp,STATUS)
def gpu():
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)
        row=next(x.strip() for x in p.stdout.splitlines() if x.strip().split(',')[0].strip()=='7')
        _,mem,util=[x.strip() for x in row.split(',')]
        return int(mem),int(util)
    except Exception as e: return None, str(e)

def main():
    st={'status':'waiting_for_gpu_lock','pid':os.getpid(),'started_utc':stamp(),'gpu_lock':str(LOCK),
        'max_training_walltime_seconds':MAX_TRAIN_SECONDS,'training_scope':'balanced_96_train_24_val_intermediate_subset'}
    write(st); started=time.monotonic()
    LOCK.parent.mkdir(parents=True,exist_ok=True)
    with LOCK.open('a+') as lf:
        while True:
            if time.monotonic()-started>MAX_WAIT_SECONDS:
                st.update(status='blocked_gpu_wait_timeout',updated_utc=stamp()); write(st); return 75
            try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                st.update(status='waiting_for_gpu_lock',updated_utc=stamp()); write(st); time.sleep(30); continue
            mem,util=gpu()
            if mem is None or mem<40960 or util>10:
                fcntl.flock(lf,fcntl.LOCK_UN)
                st.update(status='waiting_for_gpu_idle',gpu7_free_mib=mem,gpu7_utilization_percent=util,updated_utc=stamp()); write(st); time.sleep(30); continue
            break
        st.update(status='training',training_started_utc=stamp(),gpu7_free_mib=mem,gpu7_utilization_percent=util,updated_utc=stamp()); write(st)
        env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='7',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
        log=(HERE/'worker.log').open('ab',buffering=0)
        cmd=[PY,str(TRAIN),'--config',str(CONFIG)]
        child=subprocess.Popen(cmd,cwd=str(HERE),env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        st['child_pid']=child.pid; write(st)
        try:
            rc=child.wait(timeout=MAX_TRAIN_SECONDS)
        except subprocess.TimeoutExpired:
            st.update(status='walltime_stop_requested',updated_utc=stamp()); write(st)
            child.send_signal(signal.SIGTERM)
            try: rc=child.wait(timeout=120)
            except subprocess.TimeoutExpired:
                child.kill(); rc=child.wait()
        log.close()
        st.update(status='finished' if rc==0 else ('walltime_reached' if st['status']=='walltime_stop_requested' else 'failed'),
                  exit_code=rc,finished_utc=stamp(),updated_utc=stamp())
        write(st)
        return rc
if __name__=='__main__': raise SystemExit(main())
