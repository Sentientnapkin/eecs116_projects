#!/usr/bin/env python3
"""GPU-5 lock- and capacity-gated 6 TRAIN + 3 VAL bounded renderer batch."""
import fcntl, json, os, subprocess, sys, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path('/data/backups/rganapa/Sebastian')
PROJECT=ROOT/'eecs116_projects'
PY=ROOT/'venv-sim11/bin/python'
GATE=PROJECT/'research/stage1_20261128/storage/capacity_gate.py'
LOCK=Path('/tmp/stage1_20261128_gpu5.lock')
RESERVATION='stage2_depth_render_batch_20261128'
RESERVE_BYTES=512_000_000

def write_status(**obj):
    p=HERE/'batch_launcher_status.json'; q=p.with_suffix('.tmp')
    q.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n'); q.replace(p)

def gpu5_state():
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'],text=True).splitlines()
    return next([int(x.strip()) for x in line.split(',')] for line in lines
                if int(line.split(',')[0])==5)

def main():
    write_status(status='waiting_for_gpu5',pid=os.getpid(),reservation_bytes=RESERVE_BYTES)
    with open(LOCK,'a+') as lf:
        while True:
            try: fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: time.sleep(30); continue
            state=gpu5_state()
            if state[1] < 5000 and state[2] < 10: break
            fcntl.flock(lf,fcntl.LOCK_UN); time.sleep(30)
        check=subprocess.check_output([str(ROOT/'venv-teacher/bin/python'),str(GATE),'check'],text=True).strip()
        if not check.startswith('OK:'):
            write_status(status='capacity_gate_blocked',pid=os.getpid(),detail=check)
            raise RuntimeError(check)
        reserve=subprocess.run([str(ROOT/'venv-teacher/bin/python'),str(GATE),'reserve',
                                RESERVATION,str(RESERVE_BYTES)],capture_output=True,text=True)
        if reserve.returncode:
            write_status(status='reservation_failed',pid=os.getpid(),detail=reserve.stderr)
            raise RuntimeError(reserve.stderr)
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES='5',CUDAARCHS='90',
            CONTA_CACHE=str(ROOT/'gen/conta'),
            HYPERLUX_CACHE_DIR=str(PROJECT/'research/stage1_20261128/s1depthbuilds/cache'),
            XDG_CACHE_HOME=str(ROOT/'gen/xdg'),HF_HOME=str(ROOT/'hf'),OMP_NUM_THREADS='2',
            PATH=str(ROOT/'venv-sim11/bin')+':'+env.get('PATH',''))
        log=open(HERE/'batch_render.log','ab',buffering=0)
        stages=[('train',6,2),('val',3,1)]
        try:
            for split,limit,perclass in stages:
                cmd=[str(PY),'-u',str(HERE/'prepare_depth.py'),'--manifest',str(HERE/'manifest_v2.json'),
                    '--split',split,'--limit',str(limit),'--per-class',str(perclass),
                    '--status',str(HERE/f'batch_{split}_status.json')]
                write_status(status='rendering_'+split,pid=os.getpid(),child_command=cmd,
                    capacity_gate=check,gpu5=gpu5_state(),rendered_splits=stages)
                rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env).returncode
                if rc:
                    write_status(status='failed_'+split,returncode=rc,pid=os.getpid(),child_command=cmd)
                    return rc
            write_status(status='complete',pid=os.getpid(),returncode=0,
                capacity_gate=check,reservation_bytes=RESERVE_BYTES,
                train_status=str(HERE/'batch_train_status.json'),val_status=str(HERE/'batch_val_status.json'))
            return 0
        finally:
            log.close()
            subprocess.run([str(ROOT/'venv-teacher/bin/python'),str(GATE),'release',RESERVATION],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            fcntl.flock(lf,fcntl.LOCK_UN)

if __name__=='__main__': raise SystemExit(main())
