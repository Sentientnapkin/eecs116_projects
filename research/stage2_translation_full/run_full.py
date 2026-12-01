#!/usr/bin/env python3
"""One-command, detached, resumable data preparation and full translation training.

Examples:
  python run_full.py --launch
  python run_full.py --status
  python run_full.py --pause / --resume / --stop
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def alive(pid):
    if not isinstance(pid, int):
        return False
    try:
        os.kill(pid, 0)
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
        return b'run_full.py' in cmd and b'--run' in cmd
    except (ProcessLookupError, FileNotFoundError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    modes = parser.add_mutually_exclusive_group()
    for flag in ('launch', 'run', 'status', 'stop', 'pause', 'resume'):
        modes.add_argument('--' + flag, action='store_true')
    args = parser.parse_args()
    cfg = read(args.config)
    if cfg is None:
        raise SystemExit('Missing configuration: ' + str(args.config))
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / 'pipeline_status.json'
    previous = read(state_path, {})
    if args.status:
        current = read(out / 'launcher.json', {})
        print(json.dumps({'launcher': current, 'supervisor_alive': alive(current.get('pid')),
                          'pipeline': previous, 'data': read(out / 'data_status.json', {}),
                          'training': {k: v for k, v in read(out / 'artifacts/training_status.json', {}).items()
                                       if k not in ('per_flight', 'history', 'curve', 'arms')},
                          'paused': (out / 'PAUSE').exists(),
                          'stop_requested': (out / 'STOP').exists()}, indent=2))
        return
    if args.pause or args.stop:
        sentinel = out / ('PAUSE' if args.pause else 'STOP')
        sentinel.write_text(stamp() + '\n')
        print('Requested', sentinel.name, 'at', sentinel)
        return
    if args.resume:
        for name in ('PAUSE', 'STOP'):
            (out / name).unlink(missing_ok=True)
        if alive(read(out / 'launcher.json', {}).get('pid')):
            print('Removed pause/stop request; existing supervisor remains active.')
            return
        args.launch = True
    if not args.run:
        if alive(read(out / 'launcher.json', {}).get('pid')):
            print('Supervisor already running; use --status.')
            return
        missing = [str(ROOT / name) for name in ('data_pipeline.py', 'training.py',
                                                'training_model.py', 'geometry_checks.py',
                                                'resume_checks.py', 'actual_resume_check.py') if not (ROOT / name).is_file()]
        if missing:
            raise SystemExit('Preflight modules not ready: ' + ', '.join(missing))
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   PYTHONUNBUFFERED='1')
        with (out / 'pipeline.log').open('ab') as log:
            proc = subprocess.Popen([cfg['python'], '-u', str(Path(__file__).resolve()),
                                     '--config', str(args.config.resolve()), '--run'],
                                    cwd=str(ROOT.parents[1]), env=env,
                                    stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        atomic(out / 'launcher.json', {'pid': proc.pid, 'started_utc': stamp(),
                                      'config': str(args.config.resolve())})
        print('Started supervisor PID', proc.pid)
        return

    lock = (out / 'pipeline.lock').open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another supervisor owns the pipeline lock.')
    state = {'status': 'preflight', 'pid': os.getpid(), 'started_utc': stamp(),
             'phases': previous.get('phases', {}),
             'config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
             'capacity_policy': '80 GB reservation retained while generated data persists; '
                                'release only after inventory accounts for the new files'}
    atomic(state_path, state)
    child = None

    def update(**values):
        state.update(values, updated_utc=stamp())
        atomic(state_path, state)

    def stop_signal(_sig, _frame):
        (out / 'STOP').write_text(stamp() + '\n')

    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)

    def control():
        if (out / 'STOP').exists():
            raise InterruptedError('STOP requested; resume with --resume')
        while (out / 'PAUSE').exists():
            update(status='paused')
            time.sleep(10)
            if (out / 'STOP').exists():
                raise InterruptedError('STOP requested during pause')

    def run_phase(name, command, extra_env=None):
        nonlocal child
        retries = int(cfg['orchestration']['max_consecutive_phase_failures'])
        for attempt in range(1, retries + 1):
            control()
            update(status='running', phase=name, phase_attempt=attempt)
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       PYTHONUNBUFFERED='1')
            if extra_env:
                env.update(extra_env)
            with (out / (name + '.log')).open('ab') as log:
                child = subprocess.Popen(command, cwd=str(ROOT.parents[1]), env=env,
                                         stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                update(child_pid=child.pid)
                while child.poll() is None:
                    if (out / 'STOP').exists():
                        child.send_signal(signal.SIGTERM)
                        try:
                            child.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            child.kill()
                        raise InterruptedError('STOP requested; child checkpoint/cleanup attempted')
                    time.sleep(5)
                code = child.returncode
            child = None
            if name == 'training' and code == 75:
                update(status='paused', child_pid=None)
                control()
                return run_phase(name, command, extra_env)
            if code == 0:
                state['phases'][name] = {'status': 'complete', 'completed_utc': stamp()}
                update(child_pid=None)
                return
            state['phases'][name] = {'status': 'failed', 'exit_code': code,
                                     'attempt': attempt, 'log': str(out / (name + '.log'))}
            update(status='retry_wait', child_pid=None)
            if attempt < retries:
                for _ in range(int(cfg['orchestration']['phase_retry_seconds']) // 5):
                    control()
                    time.sleep(5)
        raise RuntimeError(f'{name} failed {retries} times; inspect its log and use --resume')

    py = cfg['python']
    conf = str(args.config.resolve())
    gpu_lock = None
    try:
        # Import dependencies in the same interpreter used by every child.
        run_phase('dependencies', [py, '-c', 'import numpy, torch, huggingface_hub; '
                                  'print("dependency preflight passed")'])
        gate = Path(cfg['capacity_gate'])
        check = subprocess.run([py, str(gate), 'list'], capture_output=True, text=True, check=True)
        budget = json.loads(check.stdout)
        reservation = budget['reservations'].get(cfg['reservation_name'])
        if reservation is None:
            subprocess.run([py, str(gate), 'reserve', cfg['reservation_name'],
                            str(cfg['reservation_bytes'])], check=True)
        elif int(reservation['bytes']) < int(cfg['reservation_bytes']):
            raise RuntimeError('Existing reservation is too small; do not overwrite another allocation')
        run_phase('geometry_preflight', [py, str(ROOT / 'geometry_checks.py'), '--config', conf], {'CUDA_VISIBLE_DEVICES':''})
        run_phase('resume_preflight', [py, str(ROOT / 'resume_checks.py'), '--config', conf, '--smoke'], {'CUDA_VISIBLE_DEVICES':''})
        run_phase('actual_resume_preflight', [py, str(ROOT/'actual_resume_check.py')], {'CUDA_VISIBLE_DEVICES':''})
        run_phase('data', [py, str(ROOT / 'data_pipeline.py'), '--config', conf, '--phase', 'data'])
        run_phase('training_smoke', [py, str(ROOT / 'training.py'), '--config', conf,
                                     '--smoke', '--device', 'cpu'], {'CUDA_VISIBLE_DEVICES':''})
        gpu_index = int(cfg['training']['gpu_index'])
        gpu_lock = Path(cfg['orchestration']['gpu_lock']).open('a+')
        while True:
            control()
            try:
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                has_lock = True
            except BlockingIOError:
                has_lock = False
            ready = False
            if has_lock:
                raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                                               '--format=csv,noheader,nounits'], text=True)
                row = next([int(x.strip()) for x in line.split(',')]
                           for line in raw.splitlines() if int(line.split(',')[0]) == gpu_index)
                ready = row[2] - row[1] >= cfg['training']['gpu_min_free_mib'] and row[3] < cfg['training']['gpu_max_utilization_percent']
                update(gpu_probe={'index': row[0], 'used_mib': row[1], 'total_mib': row[2],
                                  'utilization_percent': row[3]})
                if not ready:
                    fcntl.flock(gpu_lock, fcntl.LOCK_UN)
            if ready:
                break
            update(status='waiting_for_gpu', phase='training')
            time.sleep(int(cfg['training']['gpu_wait_seconds']))
        run_phase('training', [py, str(ROOT / 'training.py'), '--config', conf],
                  {'CUDA_VISIBLE_DEVICES': str(gpu_index)})
        update(status='complete', phase='complete', completed_utc=stamp())
    except InterruptedError as exc:
        update(status='stopped', detail=str(exc), child_pid=None)
    except BaseException as exc:
        update(status='blocked', error=repr(exc), child_pid=None)
        raise
    finally:
        if gpu_lock is not None:
            fcntl.flock(gpu_lock, fcntl.LOCK_UN)
            gpu_lock.close()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    main()
