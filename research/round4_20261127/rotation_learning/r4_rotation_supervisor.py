#!/usr/bin/env python3
"""Acquire a free GPU3 lease, launch the fixed pilot, and release on exit."""
import json, os, signal, subprocess, sys, time
from pathlib import Path

ROOT=Path('/data/backups/rganapa/Sebastian')
G=ROOT/'gen3/research/round4_20261127/rotation_learning'
REPO=ROOT/'eecs116_projects'
SCRIPT=REPO/'research/round4_20261127/rotation_learning/r4_rotation_pilot.py'
OUT=ROOT/'tmp/r4_rotation_pilot'
STATUS=G/'pilot_status.json';LOG=G/'pilot.log'

def atomic(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');os.replace(tmp,path)

def gpu_state(gpu):
    s=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader','-i',str(gpu)],text=True).strip()
    parts=[x.strip() for x in s.split(',')]
    return {'raw':s,'memory_mib':int(parts[1].split()[0]),'util_percent':int(parts[2].split()[0])}

def main():
    gpu=int(os.environ.get('R4_ROTATION_GPU','5'))
    if gpu not in (3,5,7):raise RuntimeError(f'GPU {gpu} is outside the allowed set 3/5/7')
    lease=ROOT/f'gen3/research/round4_20261127/gpu{gpu}_rotation_learning.lease'
    if not (ROOT/'tmp/r4_rotation_pilot/preflight.json').is_file():raise RuntimeError('preflight result missing')
    if not (ROOT/'tmp/r4_rotation_labels_128/train_manifest.json').is_file():raise RuntimeError('train labels missing')
    if not (ROOT/'tmp/r4_rotation_labels_128/val/val_manifest.json').is_file():raise RuntimeError('validation labels missing')
    try:previous=json.loads(STATUS.read_text())
    except Exception:previous={}
    retry_attempt=1 if previous.get('status')=='failed' and previous.get('worker_pid') else 0
    retry_limit=1
    try:lease.mkdir(exist_ok=False)
    except FileExistsError:raise RuntimeError(f'GPU{gpu} lease already exists: {lease}')
    acquired=True
    status={'status':'lease_acquired','pid':os.getpid(),'gpu':gpu,'lease':str(lease),'started_unix':time.time(),
            'retry_attempt':retry_attempt,'retry_limit':retry_limit,
            'prior_global_steps':json.loads((OUT/'global_steps.json').read_text()).get('count',0) if (OUT/'global_steps.json').exists() else 0,
            'prior_checkpoint_dir_exists':(OUT/'checkpoints').is_dir(),
            'prior_imu_checkpoint_exists':(OUT/'checkpoints/imu_only.pt').is_file()}
    try:
        gs=gpu_state(gpu)
        if gs['memory_mib']>0 or gs['util_percent']>10:raise RuntimeError(f'GPU{gpu} no longer free: {gs}')
        status['gpu_state_before_launch']=gs
        atomic(lease/'lease.json',status);atomic(STATUS,status)
        env=os.environ.copy();env.update({'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'})
        cmd=[sys.executable,'-B',str(SCRIPT),'--out',str(OUT),'--status-file',str(STATUS)]
        with LOG.open('ab',buffering=0) as log:
            rc=None
            for attempt in range(retry_attempt,retry_limit+1):
                status.update(status='training',retry_attempt=attempt,retry_limit=retry_limit)
                log.write((json.dumps({'event':'launch','attempt':attempt,'cmd':cmd,'gpu':gpu,'cpu_threads':2,'time':time.time()})+'\n').encode())
                p=subprocess.Popen(cmd,cwd=REPO,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                status.update(worker_pid=p.pid);atomic(STATUS,status);atomic(lease/'lease.json',status)
                try: rc=p.wait(timeout=7200)
                except subprocess.TimeoutExpired:
                    p.send_signal(signal.SIGTERM)
                    try:rc=p.wait(timeout=20)
                    except subprocess.TimeoutExpired:p.kill();rc=p.wait()
                    status.update(status='timeout',worker_pid=p.pid,exit_code=rc)
                else:status.update(status='complete' if rc==0 else 'failed',worker_pid=p.pid,exit_code=rc)
                log.write((json.dumps({'event':'exit','attempt':attempt,'exit_code':rc,'time':time.time()})+'\n').encode())
                if rc==0 or attempt>=retry_limit:break
                try:steps=json.loads((OUT/'global_steps.json').read_text()).get('count',2500)
                except Exception:steps=2500
                if steps>=2500:break
                status.update(status='bounded_retry',global_steps=steps,worker_pid=p.pid);atomic(STATUS,status)
        current={}
        try:current=json.loads(STATUS.read_text())
        except Exception:pass
        current.update(status=status['status'],worker_pid=status.get('worker_pid'),exit_code=status.get('exit_code'),
                       retry_attempt=status.get('retry_attempt'),retry_limit=retry_limit,
                       supervisor_pid=os.getpid(),finished_unix=time.time(),lease_released=True)
        atomic(STATUS,current)
    except BaseException as e:
        status.update(status='failed',error=repr(e),finished_unix=time.time())
        atomic(STATUS,status)
        raise
    finally:
        if acquired and lease.exists():
            for p in lease.iterdir():p.unlink(missing_ok=True)
            lease.rmdir()

if __name__=='__main__':main()
