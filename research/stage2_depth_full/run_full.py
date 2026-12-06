#!/usr/bin/env python3
"""Detached, resumable depth training pipeline: bootstrap -> expanded -> full.

Run `python run_full.py --launch`; inspect via `--status`; control with
`--pause`, `--resume`, or `--stop`. This supervisor never launches another
GPU-5 workload while it owns the shared lock. Render workers own that lock only
for their render phase; training acquires it after rendering has returned.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]


def stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def read(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def alive(pid) -> bool:
    if not isinstance(pid, int):
        return False
    try:
        os.kill(pid, 0)
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
        return b'run_full.py' in cmd and b'--run' in cmd
    except (ProcessLookupError, FileNotFoundError, PermissionError):
        return False


def aspath(cfg, key, default):
    return Path(cfg.get(key, default))


def module_paths() -> dict[str, Path]:
    return {name: ROOT / f'{name}.py' for name in ('data_pipeline', 'training')}


def geometry_smoke(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify the prior real one-flight GPU render/geometry receipt before data."""
    source = PROJECT / 'research/stage2_depth_data/status.json'
    status = read(source, {}) or {}
    batch = status.get('batch', {})
    rendered = status.get('rendered', [])
    if batch.get('status') != 'complete' or batch.get('returncode') != 0:
        raise RuntimeError(f'GPU geometry smoke batch is not complete: {batch}')
    if not rendered:
        raise RuntimeError('no real rendered flight in geometry smoke receipt')
    row = rendered[0]
    checks = {
        'depth_shape_20': row.get('depth_shape') == [20, 96, 128],
        'image_shape_20': row.get('image_shape') == [20, 96, 128],
        'valid_fraction': float(row.get('valid_fraction', 0)) >= 0.90,
        'focal_error': abs(float(row.get('renderer_focal_check_px', 999)) -
                           float(row.get('K_128x96', [[999]])[0][0])) < 1e-3,
        'depth_quantization_error': float(row.get('float16_quantization_abs_error_m', {}).get('max', 999)) < 0.05,
        'test745_not_opened': status.get('test745_opened') is False and batch.get('test745_opened') is False,
    }
    if not all(checks.values()):
        raise RuntimeError(f'geometry smoke receipt failed: {checks}')
    return {'status': 'passed', 'source': str(source), 'flight_id': row.get('id'), 'checks': checks,
            'evidence': {'asset_key': row.get('scene_truth', {}).get('episode_scene'),
                         'renderer_focal_check_px': row.get('renderer_focal_check_px'),
                         'valid_fraction': row.get('valid_fraction'),
                         'max_float16_abs_error_m': row.get('float16_quantization_abs_error_m', {}).get('max')}}


def data_ready_gate(cfg: dict[str, Any], stage: str) -> dict[str, Any]:
    path = Path(cfg.get('stage_manifest_paths', {}).get(stage, cfg['manifest_path']))
    m = read(path, {}) or {}
    if not m:
        # During early integration, the producer may publish only the common
        # current-stage manifest. It remains safe only when its stage matches.
        path = Path(cfg['manifest_path'])
        m = read(path, {}) or {}
    data = m.get('splits', {})
    tr, va = data.get('train', []), data.get('val', [])
    if m.get('stage') != stage or m.get('status') not in ('data_ready_subset', 'data_ready'):
        raise RuntimeError(f'{stage}: data manifest is not ready: stage={m.get("stage")} status={m.get("status")}')
    if m.get('test745_opened') is not False:
        raise RuntimeError(f'{stage}: manifest does not explicitly certify test745_opened=false')
    if int(m.get('frames_per_flight', 0)) != 20:
        raise RuntimeError(f'{stage}: manifest is not 20 frames/flight')
    if stage == 'bootstrap' and (len(tr) != 32 or len(va) != 8):
        raise RuntimeError(f'bootstrap manifest count mismatch: train={len(tr)} val={len(va)}')
    if stage == 'expanded' and (len(tr) != 512 or len(va) != 8):
        raise RuntimeError(f'expanded manifest count mismatch: train={len(tr)} val={len(va)}')
    if stage == 'full' and (m.get('built_subset') is not False or len(tr) < 1 or len(va) != 8):
        raise RuntimeError(f'full manifest did not prove full TRAIN and fixed VAL: train={len(tr)} val={len(va)}')
    tids = {r['id'] for r in tr}
    vids = {r['id'] for r in va}
    if tids & vids:
        raise RuntimeError(f'{stage}: flight split overlap')
    if any(not (x.startswith('s3tr-') or x.startswith('s3v3tr-')) for x in tids):
        raise RuntimeError(f'{stage}: non-train ID in TRAIN rows')
    if any(not x.startswith('s3v3va-') for x in vids):
        raise RuntimeError(f'{stage}: non-validation ID in VAL rows')
    protected_root = Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/strong')
    protected = set()
    for filename in ('screen_manifest.json', 'confirm_manifest.json'):
        p = protected_root / filename
        if not p.is_file():
            raise RuntimeError(f'missing frozen protection manifest {p}')
        protected.update(r['id'] for r in json.loads(p.read_text()))
    if tids & protected:
        raise RuntimeError(f'{stage}: protected screen/confirmation IDs entered TRAIN: {sorted(tids & protected)[:5]}')
    if any(not str(r.get('path', '')).endswith('.npz') for r in tr + va):
        raise RuntimeError(f'{stage}: dataset manifest contains an invalid shard path')
    for row in tr + va:
        p = Path(row['path'])
        if not p.is_absolute():
            p = Path(cfg['data_root']) / p
        if not p.is_file():
            raise RuntimeError(f'{stage}: missing depth shard {p}')
        if row.get('sha256') and sha256_file(p) != row['sha256']:
            raise RuntimeError(f'{stage}: shard hash mismatch {p}')
    # Every stage must show held-out validation assets excluded from training.
    val_assets = {r.get('asset_key') for r in va}
    train_assets = {r.get('asset_key') for r in tr}
    if None in val_assets or None in train_assets or len(val_assets) != 8:
        raise RuntimeError(f'{stage}: missing or non-unique fixed validation asset keys')
    if val_assets & train_assets:
        raise RuntimeError(f'{stage}: train asset keys overlap fixed validation assets')
    if stage == 'full':
        audit = m.get('asset_exclusion_audit', {})
        if not audit.get('protected_ids_excluded') or not audit.get('all_train_metadata_checked'):
            raise RuntimeError('full stage lacks complete protected-ID/asset exclusion audit')
        eligible_count = audit.get('eligible_train_count')
        if eligible_count is None:
            # Current data producer reports roster size before asset exclusion plus
            # the exact count removed for held-out VAL assets.
            eligible_count = len(tr) + int(audit.get('excluded_heldout_asset_count', -1))
            roster_count = int(audit.get('all_train_cache_roster_count', -1))
            if eligible_count != roster_count:
                raise RuntimeError('full-stage selected + asset-excluded IDs do not equal audited train roster count')
        if int(audit.get('selected_train_count', len(tr))) != len(tr):
            raise RuntimeError('full stage count differs from audited eligible TRAIN count')
    if m.get('asset_disjoint') is not True:
        raise RuntimeError(f'{stage}: data manifest does not explicitly certify asset_disjoint=true')
    if stage != 'bootstrap':
        bootstrap_path = Path(cfg.get('stage_manifest_paths', {}).get('bootstrap', ''))
        bootstrap = read(bootstrap_path, {}) or {}
        bt, bv = bootstrap.get('splits', {}).get('train', []), bootstrap.get('splits', {}).get('val', [])
        if len(bt) != 32 or len(bv) != 8:
            raise RuntimeError(f'{stage}: immutable bootstrap manifest is missing or malformed')
        if {(r['id'], r.get('asset_key')) for r in bv} != {(r['id'], r.get('asset_key')) for r in va}:
            raise RuntimeError(f'{stage}: held-out validation members/assets changed from bootstrap')
        if not {(r['id'], r.get('asset_key')) for r in bt}.issubset({(r['id'], r.get('asset_key')) for r in tr}):
            raise RuntimeError(f'{stage}: expanded/full TRAIN does not preserve bootstrap flight/asset membership')
    if stage == 'full':
        expanded_path = Path(cfg.get('stage_manifest_paths', {}).get('expanded', ''))
        expanded = read(expanded_path, {}) or {}
        et = expanded.get('splits', {}).get('train', [])
        if len(et) != 512 or not {(r['id'], r.get('asset_key')) for r in et}.issubset(
                {(r['id'], r.get('asset_key')) for r in tr}):
            raise RuntimeError('full TRAIN does not preserve all 512 expanded members')
    return {'status': 'passed', 'manifest': str(path), 'stage': stage,
            'train_count': len(tr), 'val_count': len(va),
            'manifest_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'test745_opened': m.get('test745_opened')}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def training_ready_gate(cfg: dict[str, Any], stage: str) -> dict[str, Any]:
    root = Path(cfg['output_dir']) / 'artifacts' / stage
    status = read(root / 'training_status.json', {}) or {}
    best, last = root / 'checkpoint_best.pt', root / 'checkpoint_last.pt'
    if status.get('status') not in ('complete', 'training_complete'):
        raise RuntimeError(f'{stage}: training status does not report complete: {status.get("status")}')
    if not best.is_file() or not last.is_file() or best.stat().st_size == 0 or last.stat().st_size == 0:
        raise RuntimeError(f'{stage}: best/last atomic checkpoints are missing or empty')
    completed = status.get('epochs_completed', status.get('completed_epochs', status.get('epoch')))
    if completed is not None and int(completed) < int(cfg['training']['epochs']):
        raise RuntimeError(f'{stage}: only {completed} epochs completed; expected {cfg["training"]["epochs"]}')
    return {'status': 'passed', 'stage': stage, 'training_status': status.get('status'),
            'epochs_completed': completed, 'best_checkpoint': str(best),
            'best_checkpoint_sha256': sha256_file(best), 'last_checkpoint': str(last),
            'last_checkpoint_sha256': sha256_file(last)}


def status_report(cfg: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    out = Path(cfg['output_dir'])
    artifacts = out / 'artifacts'
    manifest = read(Path(cfg['manifest_path']), {}) or {}
    data = read(out / 'data_status.json', {}) or {}
    training = {}
    for stage in ('bootstrap', 'expanded', 'full'):
        tr = read(artifacts / stage / 'training_status.json', {}) or {}
        training[stage] = {k: tr[k] for k in ('status', 'stage', 'epoch', 'epochs_completed',
                          'best_validation_loss', 'last_validation_loss', 'warmstart_from',
                          'optimizer_steps_completed', 'updated_utc') if k in tr}
    progress = {'phase': state.get('phase'), 'pipeline_status': state.get('status'),
                'completed_phases': sorted(k for k, v in state.get('phases', {}).items()
                                           if isinstance(v, dict) and v.get('status') == 'complete'),
                'data_stage': data.get('stage'), 'data_status': data.get('status'),
                'data_processed': data.get('processed'), 'data_train_count': data.get('train_count'),
                'data_val_count': data.get('val_count'),
                'training': training}
    return {
        'launcher': read(out / 'launcher.json', {}),
        'supervisor_alive': alive((read(out / 'launcher.json', {}) or {}).get('pid')),
        'pipeline': state,
        'paused': (out / 'PAUSE').exists(), 'stop_requested': (out / 'STOP').exists(),
        'progress': progress,
        'data': data,
        'dataset_manifest': {'stage': manifest.get('stage'), 'status': manifest.get('status'),
                             'built_subset': manifest.get('built_subset'),
                             'train_count': len(manifest.get('splits', {}).get('train', [])),
                             'val_count': len(manifest.get('splits', {}).get('val', [])),
                             'asset_disjoint': manifest.get('asset_disjoint'),
                             'test745_opened': manifest.get('test745_opened'),
                             'membership_sha256': manifest.get('membership_sha256')},
        'training': training,
        'capacity_reservations': read(Path(cfg['capacity_gate']).parent / 'reservations.json', {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    modes = parser.add_mutually_exclusive_group()
    for flag in ('launch', 'run', 'status', 'stop', 'pause', 'resume'):
        modes.add_argument('--' + flag, action='store_true')
    a = parser.parse_args()
    cfg = read(a.config)
    if cfg is None:
        raise SystemExit(f'missing configuration: {a.config}')
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / 'pipeline_status.json'
    previous = read(state_path, {}) or {}
    launcher = read(out / 'launcher.json', {}) or {}
    if a.status:
        print(json.dumps(status_report(cfg, previous), indent=2))
        return 0
    if a.pause or a.stop:
        flag = 'PAUSE' if a.pause else 'STOP'
        (out / flag).write_text(stamp() + '\n')
        print(f'requested {flag}')
        return 0
    if a.resume:
        for flag in ('PAUSE', 'STOP'):
            (out / flag).unlink(missing_ok=True)
        if alive(launcher.get('pid')):
            print('removed pause/stop sentinel; active supervisor will resume')
            return 0
        a.launch = True
    if not a.run:
        if alive(launcher.get('pid')):
            print(f"supervisor already active PID {launcher.get('pid')}; use --status")
            return 0
        missing = [str(p) for p in (*module_paths().values(),) if not p.is_file()]
        if missing:
            raise SystemExit('pipeline interfaces not ready: ' + ', '.join(missing))
        env = os.environ.copy()
        env.update(PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        with (out / 'pipeline.log').open('ab') as log:
            proc = subprocess.Popen([cfg['python'], '-u', str(Path(__file__).resolve()),
                                     '--config', str(a.config.resolve()), '--run'],
                                    cwd=str(PROJECT), env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        atomic(out / 'launcher.json', {'pid': proc.pid, 'started_utc': stamp(),
                                       'config': str(a.config.resolve())})
        print('started depth supervisor PID', proc.pid)
        return 0

    lock_path = out / 'pipeline.lock'
    lock = lock_path.open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('another depth supervisor owns the pipeline lock')

    cfg_hash = hashlib.sha256(a.config.read_bytes()).hexdigest()
    if previous.get('config_sha256') and previous.get('config_sha256') != cfg_hash:
        raise SystemExit('config changed since prior run; use a new output directory or restore the frozen config')
    state = {'status': 'preflight', 'pid': os.getpid(), 'started_utc': previous.get('started_utc', stamp()),
             'config_sha256': cfg_hash, 'phases': previous.get('phases', {}),
             'reservation_policy': '40 GB retained while data/checkpoints persist; release only after inventory accounts for outputs'}

    def update(**fields):
        state.update(fields, updated_utc=stamp())
        atomic(state_path, state)
        d = read(out / 'data_status.json', {}) or {}
        artifacts = out / 'artifacts'
        stages = {}
        for name in ('bootstrap', 'expanded', 'full'):
            t = read(artifacts / name / 'training_status.json', {}) or {}
            stages[name] = {k: t[k] for k in ('status', 'epoch', 'epochs_completed',
                            'best_validation_loss', 'warmstart_from') if k in t}
        atomic(out / 'progress.json', {
            'status': state.get('status'), 'phase': state.get('phase'),
            'updated_utc': state.get('updated_utc'), 'pid': state.get('pid'),
            'child_pid': state.get('child_pid'), 'data_stage': d.get('stage'),
            'data_status': d.get('status'), 'data_processed': d.get('processed'),
            'train_count': d.get('train_count'), 'val_count': d.get('val_count'),
            'training': stages, 'test745_opened': d.get('test745_opened')})

    def stop_signal(_sig, _frame):
        (out / 'STOP').write_text(stamp() + '\n')

    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    child: subprocess.Popen | None = None
    gpu_fd = None

    def control():
        if (out / 'STOP').exists():
            raise InterruptedError('STOP requested; resume with --resume')
        while (out / 'PAUSE').exists():
            update(status='paused')
            time.sleep(10)
            if (out / 'STOP').exists():
                raise InterruptedError('STOP requested while paused')

    def run_phase(name: str, command: list[str], env_extra=None):
        nonlocal child
        old = state.get('phases', {}).get(name, {})
        if old.get('status') == 'complete':
            return
        retries = int(cfg['orchestration']['max_consecutive_phase_failures'])
        for attempt in range(1, retries + 1):
            control()
            update(status='running', phase=name, phase_attempt=attempt)
            env = os.environ.copy()
            env.update(PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
            if env_extra:
                env.update(env_extra)
            with (out / f'{name}.log').open('ab') as log:
                child = subprocess.Popen(command, cwd=str(PROJECT), env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                update(child_pid=child.pid)
                while child.poll() is None:
                    if (out / 'STOP').exists():
                        child.send_signal(signal.SIGTERM)
                        try:
                            child.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            child.kill(); child.wait()
                        child = None
                        raise InterruptedError('STOP requested; child was sent SIGTERM')
                    if (out / 'PAUSE').exists() and not name.startswith('train_'):
                        child.send_signal(signal.SIGTERM)
                        try:
                            child.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            child.kill(); child.wait()
                        child = None
                        update(status='paused', child_pid=None, phase=name,
                               detail='resumable data/preflight child stopped at pause request')
                        control()
                        return run_phase(name, command, env_extra)
                    time.sleep(5)
                code = child.returncode
            child = None
            if name.startswith('train_') and code == 75:
                update(status='paused', child_pid=None, phase=name)
                control()
                return run_phase(name, command, env_extra)
            if code == 0:
                state.setdefault('phases', {})[name] = {'status': 'complete', 'completed_utc': stamp()}
                update(child_pid=None)
                return
            state.setdefault('phases', {})[name] = {'status': 'failed', 'attempt': attempt,
                'exit_code': code, 'log': str(out / f'{name}.log')}
            update(status='retry_wait', child_pid=None)
            if attempt < retries:
                delay = min(1800, int(cfg['orchestration']['phase_retry_seconds']) * (2 ** (attempt - 1)))
                deadline = time.monotonic() + delay
                while time.monotonic() < deadline:
                    control(); time.sleep(min(5, deadline - time.monotonic()))
        raise RuntimeError(f'{name} failed {retries} times; inspect phase log then use --resume')

    def wait_for_translation():
        status_path = Path(cfg['orchestration']['translation_status'])
        manifest_path = Path(cfg['orchestration']['translation_manifest'])
        required_train = int(cfg['orchestration']['translation_expected_train'])
        required_val = int(cfg['orchestration']['translation_expected_val'])
        while True:
            control()
            s = read(status_path, {}) or {}
            m = read(manifest_path, {}) or {}
            ready = s.get('status') in ('data_ready', 'complete', 'labels_ready')
            ready = ready and m.get('membership_counts', {}).get('train') == required_train
            ready = ready and m.get('membership_counts', {}).get('val') == required_val
            receipt = read(Path(cfg['orchestration']['translation_receipt']), {}) or {}
            records = receipt.get('records', {})
            split_counts = {}
            for r in records.values():
                split_counts[r.get('split')] = split_counts.get(r.get('split'), 0) + 1
            ready = ready and len(records) >= required_train + required_val
            ready = ready and split_counts.get('train', 0) >= required_train and split_counts.get('val', 0) >= required_val
            if ready:
                state.setdefault('phases', {})['wait_translation_data_ready'] = {
                    'status': 'complete', 'completed_utc': stamp(),
                    'translation_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    'translation_receipt_records': len(records), 'translation_split_counts': split_counts}
                update(status='running', phase='data_full', translation_data_status=s.get('status'))
                return
            update(status='waiting_for_translation_data', phase='data_full',
                   translation_status=s.get('status'), translation_records=len(records),
                   expected_records=required_train + required_val)
            time.sleep(int(cfg['orchestration']['translation_wait_seconds']))

    def gpu_acquire():
        nonlocal gpu_fd
        path = Path(cfg['orchestration']['gpu_lock'])
        path.parent.mkdir(parents=True, exist_ok=True)
        gpu_fd = path.open('a+')
        while True:
            control()
            try:
                fcntl.flock(gpu_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                update(status='waiting_for_gpu5', gpu_lock=str(path))
                time.sleep(int(cfg['orchestration']['gpu_wait_seconds']))
                continue
            raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                                           '--format=csv,noheader,nounits'], text=True)
            gpu = next([int(x.strip()) for x in line.split(',')]
                       for line in raw.splitlines() if int(line.split(',')[0]) == int(cfg['training']['gpu_index']))
            ready = gpu[2] - gpu[1] >= int(cfg['orchestration']['gpu_min_free_mib']) and \
                    gpu[3] < int(cfg['orchestration']['gpu_max_utilization_percent'])
            update(gpu5_probe={'index': gpu[0], 'used_mib': gpu[1], 'total_mib': gpu[2],
                               'utilization_percent': gpu[3], 'ready': ready})
            if ready:
                return
            fcntl.flock(gpu_fd, fcntl.LOCK_UN)
            update(status='waiting_for_gpu5')
            time.sleep(int(cfg['orchestration']['gpu_wait_seconds']))

    def gpu_release():
        nonlocal gpu_fd
        if gpu_fd is not None:
            try:
                fcntl.flock(gpu_fd, fcntl.LOCK_UN)
            finally:
                gpu_fd.close(); gpu_fd = None

    def run_gpu_training(stage: str):
        gpu_acquire()
        try:
            update(status='running', phase=f'train_{stage}', gpu_lock_owned=True)
            run_phase(f'train_{stage}', [cfg['python'], str(ROOT / 'training.py'), '--config',
                       str(a.config.resolve()), '--stage', stage], {'CUDA_VISIBLE_DEVICES': str(cfg['training']['gpu_index'])})
            gate = training_ready_gate(cfg, stage)
            state.setdefault('phases', {})[f'train_{stage}_gate'] = {
                'status': 'complete', 'completed_utc': stamp(), **gate}
            update(phase=f'train_{stage}_verified')
        finally:
            gpu_release()
            update(gpu_lock_owned=False)

    try:
        update(status='running', phase='dependencies')
        # Reserve once for all persistent rendered data and checkpoints.
        gate = Path(cfg['capacity_gate'])
        listing = subprocess.run([cfg['python'], str(gate), 'list'], capture_output=True, text=True, check=True)
        reservations = json.loads(listing.stdout).get('reservations', {})
        reserved = reservations.get(cfg['reservation_name'])
        if reserved is None:
            subprocess.run([cfg['python'], str(gate), 'reserve', cfg['reservation_name'],
                            str(cfg['reservation_bytes'])], capture_output=True, text=True, check=True)
        elif int(reserved['bytes']) < int(cfg['reservation_bytes']):
            raise RuntimeError('existing depth reservation is smaller than config; refusing to replace it')
        dep = "import numpy, torch, cv2, huggingface_hub; print('depth training dependencies available')"
        run_phase('dependencies', [cfg['python'], '-c', dep], {'CUDA_VISIBLE_DEVICES': ''})
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = ''
        check = geometry_smoke(cfg)
        state.setdefault('phases', {})['geometry_smoke'] = {'status': 'complete', 'completed_utc': stamp(), **check}
        update(phase='data_bootstrap')
        py = cfg['python']; conf = str(a.config.resolve())
        data_script = str(ROOT / 'data_pipeline.py')
        train_script = str(ROOT / 'training.py')
        run_phase('data_bootstrap', [py, data_script, '--config', conf, '--stage', 'bootstrap'])
        check = data_ready_gate(cfg, 'bootstrap')
        state.setdefault('phases', {})['data_bootstrap_gate'] = {'status': 'complete', 'completed_utc': stamp(), **check}
        update(phase='training_smoke_cpu')
        run_phase('training_smoke_cpu', [py, train_script, '--config', conf, '--stage', 'bootstrap',
                   '--smoke', '--device', 'cpu', '--resume-check'], {'CUDA_VISIBLE_DEVICES': ''})
        # Training CLI is resumable; a stage returns 75 when PAUSE is requested.
        run_gpu_training('bootstrap')
        run_phase('data_expanded', [py, data_script, '--config', conf, '--stage', 'expanded'])
        check = data_ready_gate(cfg, 'expanded')
        state.setdefault('phases', {})['data_expanded_gate'] = {'status': 'complete', 'completed_utc': stamp(), **check}
        run_gpu_training('expanded')
        wait_for_translation()
        run_phase('data_full', [py, data_script, '--config', conf, '--stage', 'full'])
        check = data_ready_gate(cfg, 'full')
        state.setdefault('phases', {})['data_full_gate'] = {'status': 'complete', 'completed_utc': stamp(), **check}
        run_gpu_training('full')
        update(status='complete', phase='complete', completed_utc=stamp(), final_stage='full')
        return 0
    except InterruptedError as exc:
        update(status='stopped', detail=str(exc), child_pid=None)
        return 75
    except BaseException as exc:
        update(status='blocked', error=repr(exc), child_pid=None)
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
        gpu_release()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
