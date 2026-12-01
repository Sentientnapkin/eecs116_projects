#!/usr/bin/env python3
"""Resumable, cache-locked full translation label materialization.

Only camera/IMU/GT metadata members are read from source ZIPs. Image frames come
from the existing gen3 cache, and every output is one atomic NPZ per flight.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = Path('/data/backups/rganapa/Sebastian')
GEN3 = ROOT / 'gen3'
CACHE = GEN3 / 'agents/net/cache'
KEEP = GEN3 / 'out/keep'
PILOT = PROJECT / 'research/stage2_translation_pilot'
PILOT_MANIFEST = PILOT / 'fixed_manifest.json'
PILOT_RECEIPT = PILOT / 'metadata_join_receipt.json'
LABEL_BUILDER = PROJECT / 'research/stage1_20261128/translation_pose_labels/build_labels.py'
CAPACITY_GATE = PROJECT / 'research/stage1_20261128/storage/capacity_gate.py'
OUT = HERE / 'data'
METADATA_CACHE = HERE / 'metadata_cache'
MANIFEST_PATH = HERE / 'data_manifest.json'
RECEIPT_PATH = HERE / 'metadata_join_receipt.json'
STATUS_PATH = HERE / 'data_status.json'
PER_ARCHIVE_LIMIT = 8_000_000
MAX_REMOTE_BYTES = 40_000_000_000
EXPECTED_MEMBERSHIP = {'train': 9682, 'val': 749}
RESERVATION_NAME = 'stage2_translation_full_data'
DEFAULT_RESERVATION_BYTES = 55_000_000_000
SCENE_FIELDS = ('scene', 'scene_variant', 'catalog', 'motion_style', 'regime')
CLASSES = {'fo': 'forest', 'ro': 'room', 'wa': 'warehouse'}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def load_builder():
    spec = importlib.util.spec_from_file_location('stage1_translation_label_builder_full', LABEL_BUILDER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # Stage-1 helpers use module globals. Override this module instance only;
    # the source script and its pilot outputs remain untouched.
    module.OUT = HERE
    module.CACHE = CACHE
    module.KEEP = KEEP
    module.REMOTE_GLOBAL_LIMIT = 1 << 62
    module.PER_ARCHIVE = PER_ARCHIVE_LIMIT
    return module


def protected_ids() -> set[str]:
    base = GEN3 / 'research/round4_20261127/strong'
    ids: set[str] = set()
    for filename in ('screen_manifest.json', 'confirm_manifest.json'):
        p = base / filename
        if not p.is_file():
            raise RuntimeError(f'missing frozen evaluation manifest: {p}')
        ids.update(r['id'] for r in json.loads(p.read_text()))
    return ids


def load_train_meta() -> dict[str, dict[str, Any]]:
    out = {}
    with (CACHE / 'train_meta.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row.get('id'):
                out[row['id']] = row
    return out


def freeze_membership() -> tuple[dict[str, list[dict[str, Any]]], str, dict[str, str]]:
    pilot = json.loads(PILOT_MANIFEST.read_text())
    if pilot.get('status') != 'frozen_before_training':
        raise RuntimeError('pilot manifest is not frozen')
    for split, expected in EXPECTED_MEMBERSHIP.items():
        if int(pilot.get('cache_membership_counts', {}).get(split, -1)) != expected:
            raise RuntimeError(f'pilot cache membership declaration mismatch for {split}')
    pilot_hash = sha(PILOT_MANIFEST)
    pilot_train = {r['id'] for r in pilot['train']}
    pilot_val = {r['id'] for r in pilot['val']}
    if len(pilot_train) != 96 or len(pilot_val) != 24 or pilot_train & pilot_val:
        raise RuntimeError('pilot selected IDs do not have expected 96/24 disjoint membership')

    train_cache = {p.stem for p in (CACHE / 'train').glob('*.npz')}
    val_cache = {p.stem for p in (CACHE / 'val').glob('*.npz')}
    if len(train_cache) != EXPECTED_MEMBERSHIP['train'] or len(val_cache) != EXPECTED_MEMBERSHIP['val']:
        raise RuntimeError(f'cache membership count differs: train={len(train_cache)} val={len(val_cache)}')
    train_meta = load_train_meta()
    protected = protected_ids()
    records: dict[str, list[dict[str, Any]]] = {'train': [], 'val': []}
    for eid in sorted(train_cache):
        row = train_meta.get(eid)
        if not row or row.get('split') != 'train' or str(row.get('roster_version')) not in ('1','3') or row.get('quality') != 'ok':
            raise RuntimeError(f'{eid}: train cache lacks eligible roster metadata')
        if not eid.startswith(('s3v3tr-', 's3tr-')) or eid in protected:
            raise RuntimeError(f'{eid}: invalid or protected train ID')
        row = dict(row)
        row.update(split='train', cache_path=str(CACHE / 'train' / f'{eid}.npz'))
        records['train'].append(row)
    keep = {p.stem: p for p in KEEP.glob('s3v3va-*.zip')}
    for eid in sorted(val_cache):
        parts = eid.split('-')
        if len(parts) != 3 or parts[1] not in CLASSES or not eid.startswith('s3v3va-'):
            raise RuntimeError(f'{eid}: unexpected validation cache ID')
        # Validation intentionally includes frozen screen/confirmation cohorts;
        # those cohorts are excluded only from training.
        row = {'id': eid, 'split': 'val', 'setting_class': CLASSES[parts[1]],
               'path': f"raw/val/{CLASSES[parts[1]]}/{eid}.zip",
               'cache_path': str(CACHE / 'val' / f'{eid}.npz')}
        if eid in keep:
            row['local_zip'] = str(keep[eid])
        records['val'].append(row)
    all_ids = {s: [r['id'] for r in rs] for s, rs in records.items()}
    if pilot_train - set(all_ids['train']) or pilot_val - set(all_ids['val']):
        raise RuntimeError('frozen pilot IDs are not subsets of full train/validation cache membership')
    if set(all_ids['train']) & set(all_ids['val']):
        raise RuntimeError('train and validation cache memberships overlap')
    membership_hashes = {s: canonical_sha(all_ids[s]) for s in records}
    membership_hashes['all'] = canonical_sha({'train': all_ids['train'], 'val': all_ids['val']})
    return records, pilot_hash, membership_hashes


def cache_preflight(records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    required = {'frames0', 'frames2', 'Tbc', 'K'}
    result = {}
    for split, rows in records.items():
        missing = []
        bad = []
        for row in rows:
            p = Path(row['cache_path'])
            if not p.is_file():
                missing.append(row['id'])
                continue
            try:
                with zipfile.ZipFile(p) as z:
                    names = {n[:-4] for n in z.namelist() if n.endswith('.npy')}
                    if not required.union({'Rcum0'}).issubset(names):
                        bad.append(row['id']); continue
                    with z.open('frames0.npy') as array:
                        version = np.lib.format.read_magic(array)
                        shape, _, dtype = (np.lib.format.read_array_header_1_0(array) if version==(1,0) else np.lib.format.read_array_header_2_0(array))
                    if len(shape) != 3 or shape[1:] != (96,128) or dtype != np.dtype('uint8'):
                        bad.append(row['id'])
            except Exception:
                bad.append(row['id'])
        result[split] = {'expected': len(rows), 'checked': len(rows), 'missing_ids': missing, 'invalid_ids': bad}
    if any(v['missing_ids'] or v['invalid_ids'] for v in result.values()):
        raise RuntimeError('cache preflight failed: '+str({k:{'missing_count':len(v['missing_ids']),'invalid_count':len(v['invalid_ids']),'first_missing':v['missing_ids'][:3],'first_invalid':v['invalid_ids'][:3]} for k,v in result.items()}))
    return result


def capacity_reserve(name: str, amount: int) -> None:
    subprocess.run([sys.executable, str(CAPACITY_GATE), 'reserve', name, str(amount)], check=True,
                   text=True, capture_output=True)


def capacity_release(name: str) -> None:
    p = subprocess.run([sys.executable, str(CAPACITY_GATE), 'release', name], text=True,
                       capture_output=True)
    if p.returncode not in (0, 2):
        raise RuntimeError(f'capacity reservation release failed: {p.stderr.strip()}')


class RetryableError(RuntimeError):
    pass


def retry_call(fn, *, attempts=4, base_delay=1.0, maximum_delay=8.0, on_retry=None):
    last = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as e:
            last = e
            if attempt + 1 == attempts:
                break
            delay = min(maximum_delay, base_delay * (2 ** attempt))
            if on_retry:
                on_retry(attempt + 1, repr(e), delay)
            time.sleep(delay)
    raise RetryableError(f'network operation failed after {attempts} attempts: {last!r}')


def verify_shard(path: Path, receipt: dict[str, Any], row: dict[str, Any], split: str) -> bool:
    if not path.is_file() or receipt.get('split') != split or receipt.get('id') != row['id'] or receipt.get('data_pipeline_sha256') != sha(Path(__file__)):
        return False
    try:
        if sha(path) != receipt.get('shard_sha256'):
            return False
        if receipt.get('cache_sha256') != sha(Path(row['cache_path'])):
            return False
        with np.load(path, allow_pickle=False) as z:
            required = {'images0', 'input_frame_index_a', 'input_frame_index_b', 'input_imu_summary_mean_std',
                        'input_imu_summary_mask', 'input_imu_sample_count', 'input_imu_offsets',
                        'input_imu_timestamps_s', 'input_imu_values_body_si', 'label_gt_body_displacement_m',
                        'label_gt_camera_displacement_m', 'calibration_K_128', 'calibration_T_body_camera', 'cache_sha256', 'input_gyro_prefix_rotation_body'}
            if not required.issubset(z.files) or str(z['cache_sha256'].item()) != receipt['cache_sha256']:
                return False
            n = len(z['input_frame_index_a'])
            return n > 0 and len(z['label_gt_body_displacement_m']) == n and z['images0'].shape[1:] == (96, 128)
    except Exception:
        return False


def scene_audit(records: dict[str, list[dict[str, Any]]], receipt_records: dict[str, Any]) -> dict[str, Any]:
    values = {}
    for split in ('train', 'val'):
        vals = {key: set() for key in SCENE_FIELDS}
        for r in records[split]:
            # Validation environment fields may be known only after metadata extraction.
            rr = receipt_records.get(r['id'], {})
            merged = {**r, **rr.get('roster_environment_keys', {}), **rr.get('episode_environment_config', {})}
            for k in SCENE_FIELDS:
                if merged.get(k) not in (None, ''):
                    vals[k].add(str(merged[k]))
        values[split] = {k: sorted(v) for k, v in vals.items()}
    overlap = {k: sorted(set(values['train'][k]) & set(values['val'][k])) for k in SCENE_FIELDS}
    return {'train': values['train'], 'val': values['val'], 'overlap': overlap,
            'interpretation': 'descriptive environment overlap audit only; no held-out-scene independence claim'}


def _source_episode(builder, row, split, fs, remote_state, status_callback=None):
    eid = row['id']
    cache_path = Path(row['cache_path'])
    cache_hash = sha(cache_path)
    cached_zip = METADATA_CACHE / split / f'{eid}.metadata.zip'
    cached_receipt = METADATA_CACHE / split / f'{eid}.source.json'
    source_hash = None
    source = None
    if row.get('local_zip') and Path(row['local_zip']).is_file():
        source = Path(row['local_zip'])
        source_hash = sha(source)
        source_kind = 'local ZIP metadata extraction'
    else:
        if fs is None:
            from huggingface_hub import HfFileSystem
            fs = HfFileSystem()
        hp = builder.REMOTE_PREFIX + row['path']
        info = retry_call(lambda: fs.info(hp), on_retry=(lambda n, err, delay: status_callback and status_callback(
            {'event': 'retry', 'id': eid, 'operation': 'hf_info', 'attempt': n, 'error': err, 'delay_s': delay})))
        source = (fs, hp, int(info['size']))
        lfs = getattr(info.get('lfs'), 'sha256', None)
        expected = row.get('sha256')
        if expected and lfs and expected != lfs:
            raise RuntimeError(f'{eid}: HF LFS SHA mismatch')
        row['_hf_lfs_sha256'] = lfs
        row['_archive_bytes'] = int(info['size'])
        source_hash = lfs or expected
        source_kind = 'HF byte-range metadata members only'

    def check_episode_id(ep):
        cfg = ep.config if isinstance(ep.config, dict) else {}
        name = cfg.get('episode', {}).get('name')
        fid = cfg.get('meta', {}).get('flight', {}).get('id')
        if row['id'] not in (name, fid):
            raise RuntimeError(f"{eid}: archive config ID mismatch (episode={name!r}, flight={fid!r})")
        return ep

    if cached_zip.is_file() and cached_receipt.is_file():
        cr = json.loads(cached_receipt.read_text())
        if cr.get('cache_sha256') == cache_hash and cr.get('source_hash') == source_hash and cr.get('source_kind') == source_kind:
            from viobench.tools.datasets.storage import read_episode
            try:
                return check_episode_id(read_episode(cached_zip, frames='none')), cr, fs
            except Exception:
                cached_zip.unlink(missing_ok=True)

    cached_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = cached_zip.with_name(cached_zip.name + f'.{os.getpid()}.tmp')
    if isinstance(source, Path):
        uncompressed = builder.make_metadata_zip(source, tmp)
        detail = {'source_path': str(source), 'archive_sha256': source_hash}
    else:
        fs_obj, hp, size = source
        def count(n):
            remote_state[0] += n
            if remote_state[0] > MAX_REMOTE_BYTES:
                raise RuntimeError(f'metadata HTTP range budget exceeded ({MAX_REMOTE_BYTES} bytes)')
        # Retry network-range failures at the archive operation boundary. A failed
        # attempt discards the partial temporary ZIP and is visible in status.
        rf_holder = []
        def read_metadata():
            tmp.unlink(missing_ok=True)
            rf = builder.RangeFile(fs_obj, hp, size, PER_ARCHIVE_LIMIT, count)
            rf_holder[:] = [rf]
            return builder.make_metadata_zip(rf, tmp)
        uncompressed = retry_call(read_metadata, on_retry=(lambda n, err, delay: status_callback and status_callback(
            {'event': 'retry', 'id': eid, 'operation': 'zip_ranges', 'attempt': n, 'error': err, 'delay_s': delay})))
        rf = rf_holder[-1]
        if rf.nread > PER_ARCHIVE_LIMIT:
            raise RuntimeError(f'{eid}: archive range read exceeded {PER_ARCHIVE_LIMIT}')
        detail = {'path': row['path'], 'expected_sha256': row.get('sha256'),
                  'hf_lfs_sha256': row.get('_hf_lfs_sha256'), 'archive_bytes': row.get('_archive_bytes'),
                  'range_bytes': rf.nread}
    os.replace(tmp, cached_zip)
    cr = {'id': eid, 'split': split, 'source_kind': source_kind, 'source_hash': source_hash,
          'cache_sha256': cache_hash, 'metadata_zip_sha256': sha(cached_zip),
          'metadata_uncompressed_bytes': int(uncompressed), **detail}
    atomic_json(cached_receipt, cr)
    from viobench.tools.datasets.storage import read_episode
    return check_episode_id(read_episode(cached_zip, frames='none')), cr, fs


def build_dataset(config: dict[str, Any] | None = None, status_callback=None) -> dict[str, Any]:
    """Build/resume full shards. Set ``limit`` in config for a bounded smoke run."""
    global CACHE, KEEP, OUT, METADATA_CACHE, MANIFEST_PATH, RECEIPT_PATH, STATUS_PATH
    global EXPECTED_MEMBERSHIP, PER_ARCHIVE_LIMIT, MAX_REMOTE_BYTES
    config = config or {}
    if "data" in config:
        config = {**config["data"], **{k: config[k] for k in ("limit", "smoke", "reserve_capacity") if k in config}}
    CACHE = Path(config.get('cache_root', CACHE))
    OUT = Path(config.get('output_dir', HERE / 'data'))
    METADATA_CACHE = Path(config.get('metadata_dir', HERE / 'metadata_cache'))
    MANIFEST_PATH = HERE / 'data_manifest.json'
    RECEIPT_PATH = HERE / 'metadata_join_receipt.json'
    STATUS_PATH = HERE / 'data_status.json'
    KEEP = GEN3 / 'out/keep'
    EXPECTED_MEMBERSHIP = {'train': int(config.get('expected_train_flights', 9682)),
                           'val': int(config.get('expected_val_flights', 749))}
    PER_ARCHIVE_LIMIT = int(config.get('max_per_archive_bytes', config.get('max_per_archive_bytes', 8_000_000)))
    MAX_REMOTE_BYTES = int(config.get('max_remote_bytes', 40_000_000_000))
    limit = config.get('limit')
    smoke = bool(config.get('smoke', False))
    if smoke and limit is None:
        limit = 2
    records, pilot_hash, membership_hashes = freeze_membership()
    preflight = cache_preflight(records)
    all_ids = {s: [r['id'] for r in rows] for s, rows in records.items()}
    manifest_core = {'schema_version': 1, 'status': 'frozen_before_materialization',
                     'data_pipeline_sha256': sha(Path(__file__)), 'label_builder_sha256': sha(LABEL_BUILDER), 'pilot_manifest_sha256': pilot_hash, 'membership_counts': {s: len(v) for s, v in all_ids.items()},
                     'membership_sha256': membership_hashes, 'train_ids': all_ids['train'], 'val_ids': all_ids['val'],
                     'pilot_ids_preserved': True, 'frozen_screen_confirmation_ids_excluded_from_training': True,
                     'test745_opened': False, 'cache_preflight': preflight,
                     'cache_root': str(CACHE), 'archive_source': 'SentientNapkin/viobench-stage3',
                     'metadata_only': True, 'full_video_or_full_zip_downloads': False,
                     'labels': {'horizons_frames': [5, 10], 'frame_rate_hz': 20,
                                'definition': 'R_world_body(t0).T @ (p_world_body(t1)-p_world_body(t0))',
                                'camera_labels_optional': True, 'extrinsics_are_not_model_inputs': True},
                     'environment_overlap_audit': 'reported from source metadata; no held-out-scene claim'}
    existing_manifest = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.is_file() else None
    if existing_manifest and existing_manifest.get('membership_sha256') != membership_hashes:
        raise RuntimeError('existing full dataset manifest has different frozen cache membership')
    atomic_json(MANIFEST_PATH, {**manifest_core, 'manifest_sha256': canonical_sha(manifest_core)})
    reservation_name = str(config.get('capacity_reservation_name', RESERVATION_NAME))
    reserve_bytes = int(config.get('capacity_reservation_bytes', DEFAULT_RESERVATION_BYTES))
    owns_reservation = False
    if config.get('reserve_capacity', False):
        capacity_reserve(reservation_name, min(reserve_bytes, 256_000_000) if limit else reserve_bytes)
        owns_reservation = True
    selected = {s: rows[:limit] if limit else rows for s, rows in records.items()}
    # Smoke uses actual frozen members, with distinct IDs in both splits.
    for split in ('train', 'val'):
        if len(selected[split]) < (2 if smoke else 1):
            raise RuntimeError(f'insufficient {split} records for requested run')
    pilot = json.loads(PILOT_RECEIPT.read_text()) if PILOT_RECEIPT.is_file() else {'records': {}}
    pilot_rows = pilot.get('records', {})
    receipt = json.loads(RECEIPT_PATH.read_text()) if RECEIPT_PATH.is_file() else {}
    if receipt.get('membership_sha256') not in (None, membership_hashes):
        raise RuntimeError('existing receipt membership differs from frozen full cache')
    receipt_records = receipt.get('records', {})
    receipt_records = {k: v for k, v in receipt_records.items() if k in set(all_ids['train'] + all_ids['val'])}
    remote_state = [int(receipt.get('remote_range_bytes', 0))]
    builder = load_builder()
    fs = None
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'val'):
        (OUT / split).mkdir(parents=True, exist_ok=True)
        (METADATA_CACHE / split).mkdir(parents=True, exist_ok=True)
    status = {'status': 'building', 'pid': os.getpid(), 'membership_counts': {s: len(v) for s, v in all_ids.items()},
              'processed_target': {s: len(selected[s]) for s in selected}, 'processed': {'train': 0, 'val': 0},
              'remote_range_bytes': remote_state[0], 'per_archive_range_limit_bytes': PER_ARCHIVE_LIMIT,
              'metadata_only': True, 'test745_opened': False, 'capacity_reservation_name': reservation_name if owns_reservation else None,
              'retryable_failed_ids': []}
    atomic_json(STATUS_PATH, status)
    try:
        for split in ('train', 'val'):
            for index, row in enumerate(selected[split]):
                eid = row['id']
                out = OUT / split / f'{eid}.npz'
                rec = receipt_records.get(eid, {})
                if verify_shard(out, rec, row, split):
                    status['processed'][split] += 1
                    continue
                try:
                    ep, src, fs = _source_episode(builder, row, split, fs, remote_state, status_callback)
                    # Prefer the prior pilot's 120 exact shards only after this run
                    # has verified the source ID/hash and current cache hash, and has
                    # persisted the metadata-only source ZIP in metadata_cache.
                    old = PILOT / 'data' / f'{split}_{eid}.npz'
                    oldrec = pilot_rows.get(eid, {})
                    same_cache = oldrec.get('cache_sha256') == sha(Path(row['cache_path']))
                    same_source = (src.get('archive_sha256') == oldrec.get('archive_sha256') if row.get('local_zip') else
                                   bool(oldrec.get('expected_sha256') and oldrec.get('hf_lfs_sha256') == oldrec.get('expected_sha256')
                                        and src.get('hf_lfs_sha256') == oldrec.get('hf_lfs_sha256')))
                    if False and old.is_file() and same_cache and same_source: # original pilot lacks gyro-prefix field
                        tmpout = out.with_suffix('.npz.tmp')
                        shutil.copyfile(old, tmpout)
                        os.replace(tmpout, out)
                        src.update({'id': eid, 'shard_path': str(out.relative_to(HERE)),
                                    'shard_sha256': sha(out), 'examples': oldrec.get('examples'),
                                    'source_kind': 'verified prior pilot shard; source/cache hashes match'})
                        receipt_records[eid] = src
                        status['processed'][split] += 1
                        continue
                    payload, dropped = builder.build_flight(ep, row, split)
                    # prep2.py forms Rcum0 exclusively from measured body gyroscope.
                    # Keep one sensor-only prefix per image, avoiding repeated window
                    # integration during hundreds of full training epochs.
                    with np.load(row['cache_path'], allow_pickle=False) as sensor_cache:
                        rotations = np.asarray(sensor_cache['Rcum0'], dtype=np.float32).reshape(-1, 3, 3)
                    if len(rotations) != len(payload['images0']) or not np.isfinite(rotations).all():
                        raise RuntimeError(f'{eid}: invalid sensor gyro-prefix cache')
                    intr=np.asarray(payload['calibration_K_128'],dtype=np.float64)
                    if intr.shape==(4,):
                        fx,fy,cx,cy=intr;intr=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],dtype=np.float64)
                    if intr.shape!=(3,3): raise RuntimeError(f'{eid}: invalid calibration')
                    payload['calibration_K_128']=intr
                    payload['input_gyro_prefix_rotation_body'] = rotations
                    payload['input_gyro_prefix_provenance'] = np.array('measured gyro only; learned_c/prep2.py Rc[idx_end]; raw-frame phase0')
                    cfg = ep.config if isinstance(ep.config, dict) else {}
                    env = {k: cfg.get(k) for k in ('scene', 'scene_id', 'scene_name', 'environment', 'mesh',
                          'world', 'catalog', 'setting_class', 'episode') if k in cfg}
                    src.update({'split': split, 'setting_class': row.get('setting_class'),
                                'scene': row.get('scene'), 'scene_variant': row.get('scene_variant'),
                                'roster_environment_keys': {k: row.get(k) for k in SCENE_FIELDS},
                                'episode_environment_config': env,
                                'frames': int(len(payload['images0'])),
                                'examples': int(len(payload['input_frame_index_a'])), 'dropped_counts': dropped,
                                'cache_endpoint_mapping': 'frames0 anchor j -> source camera frame 5*j; K5=+1 anchor; K10=+2 phase0 anchors',
                                'cached_pixel_resolution': [128, 96],
                                'calibration_resolution_note': 'K uses native 128x96 cache pixels; no resize or half-scale transform',
                                'calibration_K_shape': list(payload['calibration_K_128'].shape),
                                'extrinsics_role': 'calibration metadata only; never a model input by default'})
                    tmpout = out.with_suffix('.npz.tmp')
                    with tmpout.open('wb') as f:
                        np.savez_compressed(f, **payload)
                        f.flush(); os.fsync(f.fileno())
                    os.replace(tmpout, out)
                    src.update({'id': eid, 'shard_path': str(out.relative_to(HERE)), 'shard_sha256': sha(out),
                                'cache_sha256': sha(Path(row['cache_path'])), 'data_pipeline_sha256': sha(Path(__file__))})
                    receipt_records[eid] = src
                    status['processed'][split] += 1
                except Exception as e:
                    status['status'] = 'retry_later'
                    status['last_failure'] = {'id': eid, 'split': split, 'error': repr(e), 'position': index}
                    status['retryable_failed_ids'] = [eid]
                    status['remote_range_bytes'] = remote_state[0]
                    atomic_json(STATUS_PATH, status)
                    atomic_json(RECEIPT_PATH, {'status': 'retry_later', 'membership_sha256': membership_hashes,
                                 'records': receipt_records, 'remote_range_bytes': remote_state[0], 'test745_opened': False})
                    raise
                status['remote_range_bytes'] = remote_state[0]
                if status_callback:
                    status_callback({'event': 'flight_complete', 'split': split, 'id': eid,
                                     'position': index + 1, 'total': len(selected[split])})
                atomic_json(STATUS_PATH, status)
                atomic_json(RECEIPT_PATH, {'status': 'building', 'membership_sha256': membership_hashes,
                             'records': receipt_records, 'remote_range_bytes': remote_state[0], 'test745_opened': False})
        audit = scene_audit(records, receipt_records)
        manifest = {**manifest_core, 'environment_overlap_audit': audit,
                    'data_shards': {s: [{'id': r['id'], 'setting_class': r.get('setting_class'), 'examples': receipt_records[r['id']]['examples'], 'sha256': receipt_records[r['id']]['shard_sha256'], 'path': str((OUT / s / f"{r['id']}.npz").resolve())} for r in selected[s]] for s in selected},
                    'built_subset': bool(limit), 'built_counts': {s: len(selected[s]) for s in selected},
                    'total_expected_examples_estimate': {s: sum(receipt_records[r['id']].get('examples', 0)
                                                       for r in selected[s] if r['id'] in receipt_records)
                                                         for s in selected}}
        atomic_json(MANIFEST_PATH, {**manifest, 'manifest_sha256': canonical_sha(manifest)})
        bytes_written = sum((OUT / s / f"{r['id']}.npz").stat().st_size for s in selected
                            for r in selected[s] if (OUT / s / f"{r['id']}.npz").exists())
        meta_bytes = sum(p.stat().st_size for p in METADATA_CACHE.rglob('*') if p.is_file())
        final = {'status': 'data_ready_subset' if limit else 'data_ready',
                 'membership_counts': {s: len(v) for s, v in all_ids.items()},
                 'built_counts': {s: len(selected[s]) for s in selected},
                 'actual_examples_written': manifest['total_expected_examples_estimate'],
                 'output_npz_bytes': bytes_written, 'persistent_metadata_cache_bytes': meta_bytes,
                 'remote_range_bytes': remote_state[0], 'per_archive_range_limit_bytes': PER_ARCHIVE_LIMIT,
                 'runtime_storage_forecast_bytes': int(config.get('capacity_reservation_bytes', DEFAULT_RESERVATION_BYTES)),
                 'capacity_reservation_name': reservation_name if owns_reservation else None,
                 'environment_overlap_audit': audit, 'test745_opened': False,
                 'validation_usage_note': 'All 749 validation cache flights are development data for checkpoint selection, not a final benchmark.'}
        atomic_json(RECEIPT_PATH, {'status': final['status'], 'manifest_sha256': sha(MANIFEST_PATH),
                     'membership_sha256': membership_hashes, 'records': receipt_records,
                     'remote_range_bytes': remote_state[0], 'output_npz_bytes': bytes_written,
                     'persistent_metadata_cache_bytes': meta_bytes, 'environment_overlap_audit': audit,
                     'test745_opened': False})
        atomic_json(STATUS_PATH, final)
        if owns_reservation and limit:
            capacity_release(reservation_name)
        return final
    except Exception:
        if owns_reservation and limit:
            capacity_release(reservation_name)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='orchestrator JSON config')
    parser.add_argument('--phase', choices=['data'], default='data')
    parser.add_argument('--limit', type=int, help='bounded number of flights per split')
    parser.add_argument('--smoke', action='store_true', help='build two real train and two real validation flights')
    parser.add_argument('--reserve-capacity', action='store_true', help='reserve the configured capacity forecast before writing')
    args = parser.parse_args()
    config = json.loads(args.config.read_text()) if args.config else {}
    if args.limit is not None: config['limit'] = args.limit
    if args.smoke: config['smoke'] = True
    if args.reserve_capacity: config['reserve_capacity'] = True
    try:
        result = build_dataset(config, status_callback=lambda x: print(json.dumps(x), flush=True))
        print(json.dumps(result, indent=2))
        return 0
    except Exception as e:
        print(f'data phase failed: {e!r}', file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
