#!/usr/bin/env python3
"""Bounded, resumable Stage-2 sharp-depth labels for cached Stage-3 flights.

Only TRAIN/VAL membership and metadata are read. TRAIN archives are accessed via
small HTTP ZIP ranges for episode/pose/camera members; cached RGB comes from the
existing 128x96 net cache. Rendering is capped by --limit and default is one
TRAIN flight. No archive image members or protected TEST data are read.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path('/data/backups/rganapa/Sebastian')
PROJECT = Path(__file__).resolve().parents[2]
GEN3 = ROOT / 'gen3'
CACHE = GEN3 / 'agents/net/cache'
KEEP = GEN3 / 'out/keep'
OUT = Path(__file__).resolve().parent
DEPTH_OUT = OUT / 'out'
META = CACHE / 'train_meta.jsonl'
REMOTE_PREFIX = 'datasets/SentientNapkin/viobench-stage3/'
PER_ARCHIVE_RANGE_CAP = 8_000_000
REMOTE_GLOBAL_RANGE_CAP = 512_000_000
W, H = 128, 96
LABEL_CACHE_INDICES = np.linspace(10, 229, 20, dtype=np.int64)

sys.path.insert(0, str(PROJECT / 'research/round4_20261127/rotation_learning'))
from r4_rotation_labels import RangeFile, make_metadata_zip  # noqa: E402
sys.path.insert(0, '/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode  # noqa: E402
sys.path.insert(0, str(ROOT / 'gen3/research/i5'))
from rr import Flight, make_renderer  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def protected_ids():
    base = GEN3 / 'research/round4_20261127/strong'
    ids = set()
    for name in ('screen_manifest.json', 'confirm_manifest.json'):
        for row in json.loads((base / name).read_text()):
            ids.add(row['id'])
    return ids


def select_manifest():
    protected = protected_ids()
    rows = [json.loads(line) for line in META.read_text().splitlines()]
    candidates = [r for r in rows if r.get('split') == 'train' and
                  str(r.get('roster_version')) == '3' and r.get('quality') == 'ok' and
                  r.get('id', '').startswith('s3v3tr-') and
                  (CACHE / 'train' / f"{r.get('id')}.npz").is_file() and
                  r.get('id') not in protected and r.get('scene')]
    byclass = defaultdict(list)
    for r in candidates:
        byclass[r['setting_class']].append(r)
    for cls in byclass:
        byclass[cls].sort(key=lambda r: (str(r['scene']), int(r.get('seed') or 0), r['id']))
    train, scenes, cursor = [], set(), {c: 0 for c in byclass}
    quotas = {'forest': 11, 'room': 11, 'warehouse': 10}
    while len(train) < 32:
        moved = False
        for cls in ('forest', 'room', 'warehouse'):
            if sum(r['setting_class'] == cls for r in train) >= quotas[cls]:
                continue
            arr = byclass.get(cls, [])
            while cursor.get(cls, 0) < len(arr):
                r = arr[cursor[cls]]
                cursor[cls] += 1
                scene = r['scene']
                if scene not in scenes:
                    train.append(r)
                    scenes.add(scene)
                    moved = True
                    break
        if not moved:
            raise RuntimeError(f'cannot fill 32 TRAIN with one flight per scene; got {len(train)}')

    val_candidates = []
    for p in KEEP.glob('s3v3va-*.zip'):
        if p.stem in protected or not (CACHE / 'val' / f'{p.stem}.npz').is_file():
            continue
        cls = p.stem.split('-')[1]
        if cls not in ('fo', 'ro', 'wa'):
            continue
        val_candidates.append({'id': p.stem, 'split': 'val', 'setting_class':
                               {'fo': 'forest', 'ro': 'room', 'wa': 'warehouse'}[cls],
                               'source_zip': str(p)})
    val_candidates.sort(key=lambda r: r['id'])
    val, seen = [], set()
    # Deterministic class-balanced selection, independent of labels/outcomes.
    vquotas = {'forest': 3, 'room': 3, 'warehouse': 2}
    for r in val_candidates:
        cls = r['setting_class']
        if sum(x['setting_class'] == cls for x in val) >= vquotas[cls]:
            continue
        # The exact source scene is joined below; this pass only fixes flight membership.
        val.append(r)
        if len(val) == 8:
            break
    if len(val) != 8:
        raise RuntimeError(f'only {len(val)} cache-backed non-protected VAL flights found')
    for r in val: r['zip_sha256']=sha256(r['source_zip'])
    return train, val, protected


def remote_episode(record, fs, remote_state):
    path = REMOTE_PREFIX + record['path']
    info = fs.info(path)
    expected = record.get('sha256', '')
    lfs = getattr(info.get('lfs'), 'sha256', None)
    if expected and lfs and expected != lfs:
        raise RuntimeError(f"{record['id']}: manifest/HF LFS SHA mismatch")
    if int(info['size']) != int(record.get('bytes', info['size'])):
        raise RuntimeError(f"{record['id']}: manifest/HF byte-size mismatch")
    tmp = DEPTH_OUT / f".{record['id']}.metadata.tmp.zip"
    def count(n):
        remote_state[0] += n
        if n > PER_ARCHIVE_RANGE_CAP or remote_state[0] > REMOTE_GLOBAL_RANGE_CAP:
            raise RuntimeError('metadata ZIP range budget exceeded')
    rf = RangeFile(fs, path, int(info['size']), PER_ARCHIVE_RANGE_CAP, count)
    try:
        uncompressed = make_metadata_zip(rf, tmp)
        if rf.nread > PER_ARCHIVE_RANGE_CAP:
            raise RuntimeError('per archive range cap exceeded')
        ep = read_episode(tmp, frames='none')
    finally:
        tmp.unlink(missing_ok=True)
    return ep, {'source': 'HF ZIP byte ranges, metadata members only', 'path': record['path'],
                'archive_size': int(info['size']), 'manifest_sha256': expected,
                'hf_lfs_sha256': lfs, 'range_bytes': rf.nread,
                'metadata_uncompressed_bytes': uncompressed}


def local_val_episode(record):
    src = Path(record['source_zip'])
    tmp = DEPTH_OUT / f".{record['id']}.metadata.tmp.zip"
    try:
        uncompressed = make_metadata_zip(src, tmp)
        ep = read_episode(tmp, frames='none')
    finally:
        tmp.unlink(missing_ok=True)
    return ep, {'source': str(src), 'archive_bytes': src.stat().st_size,
                'archive_sha256': record.get('zip_sha256'),
                'metadata_uncompressed_bytes': uncompressed,
                'metadata_read': 'local ZIP metadata members only'}


def cache_rgb(split, eid, indices):
    p = CACHE / split / f'{eid}.npz'
    with np.load(p, allow_pickle=False) as z:
        if 'frames0' not in z.files or 'K' not in z.files or 'Tbc' not in z.files:
            raise RuntimeError(f'{eid}: cache missing frames0/K/Tbc')
        frames = np.asarray(z['frames0'], dtype=np.uint8)
        Kcache = np.asarray(z['K'], dtype=np.float64)
    if frames.shape[1:] != (H, W):
        raise RuntimeError(f'{eid}: expected cached RGB at 128x96, got {frames.shape}')
    if frames.shape[0] != 240 or not np.array_equal(indices, LABEL_CACHE_INDICES):
        raise RuntimeError(f'{eid}: unexpected phase-0 cache index mapping')
    return frames[indices].copy(), Kcache, p


def scene_truth_check(row, ep):
    meta = ep.meta
    spawn = meta.get('spawn', {})
    flight = meta.get('flight', {})
    scene = str(row.get('scene') or row.get('roster_scene') or row.get('asset_key') or '')
    embedded = str(flight.get('glb') or spawn.get('scene') or '')
    # Roster uses display names, whereas spawn.scene uses an opaque asset key.
    # Keep both; name inequality is not evidence that the renderer used a wrong
    # asset. Rendering resolves episode metadata, never the roster display name.
    if not embedded:
        raise RuntimeError(f"{row['id']}: episode contains no renderable scene identity")
    sys.path.insert(0, str(OUT))
    from audit_scene_membership import asset as canonical_asset
    actual_asset = canonical_asset(ep)['asset_key']
    expected_asset = row.get('asset_key')
    if expected_asset and actual_asset != expected_asset:
        raise RuntimeError(f"{row['id']}: episode asset {actual_asset} != audited asset {expected_asset}")
    return {'roster_scene': scene, 'episode_scene': embedded,
            'canonical_asset_key': actual_asset,
            'audited_asset_key': expected_asset,
            'scene_translation': spawn.get('scene_translation'),
            'scene_yaw': spawn.get('scene_yaw'),
            'name_mapping_verified': embedded == scene,
            'cross_split_scene_disjointness': 'not established; compare resolved asset keys',
            'render_asset_source': 'episode flight.glb or spawn.scene',
            'source': 'TRAIN roster display name + episode asset identity'}



def edge_mask(depth, valid):
    # Mark both sides of a local depth discontinuity. Threshold is a documented
    # label flag, not a depth-validity criterion.
    edge = np.zeros(depth.shape, dtype=bool)
    for dy, dx in ((0, 1), (1, 0)):
        a = depth[:, :depth.shape[1]-dx or None, :depth.shape[2]-dy or None]
        # Use explicit neighbor slices for each direction.
        if dy == 0:
            aa, bb = depth[:, :, :-1], depth[:, :, 1:]
            va, vb = valid[:, :, :-1], valid[:, :, 1:]
            ea = (np.abs(aa-bb) > np.maximum(0.02, 0.02*np.minimum(aa, bb))) | (va != vb)
            edge[:, :, :-1] |= ea; edge[:, :, 1:] |= ea
        else:
            aa, bb = depth[:, :-1, :], depth[:, 1:, :]
            va, vb = valid[:, :-1, :], valid[:, 1:, :]
            ea = (np.abs(aa-bb) > np.maximum(0.02, 0.02*np.minimum(aa, bb))) | (va != vb)
            edge[:, :-1, :] |= ea; edge[:, 1:, :] |= ea
    return edge


def render_train(row, ep, source_receipt, out_dir, split):
    eid = row['id']
    indices = LABEL_CACHE_INDICES
    rgb, Kcache, cache_path = cache_rgb(split, eid, indices)
    expected_cache_sha = row.get('cached_rgb_sha256')
    if expected_cache_sha and sha256(cache_path) != expected_cache_sha:
        raise RuntimeError(f'{eid}: cached RGB SHA changed after split audit')
    # Adapt rr.Flight to the metadata-only archive assembled above. Never invoke
    # Flight.frame(), which would require original ZIP RGB.
    fov = float(ep.config['camera']['horizontal_fov_degrees'])
    c = ep.config['camera']
    Kfull = np.array([[c['fx'], 0, c['cx']], [0, c['fy'], c['cy']], [0, 0, 1]], dtype=np.float64)
    iw, ih = int(ep.config['image']['width']), int(ep.config['image']['height'])
    sx, sy = W/iw, H/ih
    K = np.array([[Kfull[0,0]*sx, 0, (Kfull[0,2]+.5)*sx-.5],
                  [0, Kfull[1,1]*sy, (Kfull[1,2]+.5)*sy-.5], [0,0,1]], dtype=np.float64)
    if Kcache.shape==(4,):
        fx,fy,cx,cy=Kcache;Kcache=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],dtype=np.float64)
    if not np.allclose(K, Kcache, rtol=1e-7, atol=1e-6):
        raise RuntimeError(f'{eid}: resized metadata K != cached input K: {K.tolist()} vs {Kcache.tolist()}')

    # Reuse the exact rr camera/pose implementation via a minimal Flight object.
    import io
    import cv2
    from rr import qmat
    f = object.__new__(Flight)
    f.ep = {'name': eid}; f.cfg = ep.config; f.meta = ep.meta
    f.gt_t = np.asarray(ep.ground_truth[:,0], dtype=np.float64)
    # official reader q layout is xyzw; rr expects wxyz.
    f.gt_p = np.asarray(ep.ground_truth[:,1:4], dtype=np.float64)
    f.gt_q = np.asarray(ep.ground_truth[:,4:8], dtype=np.float64)[:,[3,0,1,2]]
    f.ft = np.asarray(ep.frame_times, dtype=np.float64)
    f.T_bc = np.asarray(ep.T_body_camera, dtype=np.float64)
    spawn = ep.meta['spawn']; f.t_sc = np.asarray(spawn['scene_translation'], dtype=np.float64)
    cy, syaw = spawn['scene_yaw']; f.Rz = np.array([[cy,-syaw,0],[syaw,cy,0],[0,0,1]], dtype=np.float64)
    f.fov = fov; f.K = Kfull
    fl = ep.meta.get('flight', {}); f.scene = fl.get('glb') or ('conta:' + spawn['scene'])
    scene_path = f.scene if f.scene.endswith('.glb') else None
    if scene_path is None:
        import conta
        scene_path = conta.resolve(f.scene)
    if not os.path.isfile(scene_path):
        raise FileNotFoundError(f'{eid}: resolved scene geometry missing: {scene_path}')
    import hyperlux
    from hyperlux.camera import Depth
    scene = hyperlux.load_scene(scene_path, fidelity='high', preserve_instances=True)
    renderer = make_renderer(W, H, 20, [Depth()])
    renderer.init(scene)
    cameras = np.stack([f.cam_row(renderer, f.ft[int(i)*5]) for i in indices])
    # Validate actual renderer pixel ray/intrinsics, including pixel-center rule.
    row0 = cameras[0]
    d00, du, dv = row0[3:6], row0[6:9], row0[9:12]
    focal_render = W / np.linalg.norm(du) * np.linalg.norm(d00 + du/2 + dv/2)
    if not np.isclose(focal_render, K[0,0], rtol=2e-5, atol=2e-4):
        raise RuntimeError(f'{eid}: physical renderer focal={focal_render} differs from K={K[0,0]}')
    renderer.set_cameras(cameras); renderer.render(); renderer.synchronize()
    handles = {type(d).__name__: h for d,h in renderer.outputs.items()}
    depth32 = handles['Depth'].read().copy().astype(np.float32)
    valid = np.isfinite(depth32) & (depth32 > 0)
    depth32[~valid] = 0.0
    edges = edge_mask(depth32, valid)
    depth16 = depth32.astype(np.float16)
    # Ensure no valid positive depth underflows to zero in the stored labels.
    if np.any(valid & (depth16 <= 0)):
        raise RuntimeError(f'{eid}: float16 quantization erased valid depth')
    times = f.ft[indices*5].astype(np.float64)
    Twc = []
    for i in indices:
        R, p = f.cam_world(f.ft[int(i)*5])
        T = np.eye(4, dtype=np.float64); T[:3,:3] = R; T[:3,3] = p; Twc.append(T)
    Twc = np.stack(Twc)
    # Per-flight atomic NPZ output. Resume trusts only complete files plus receipt.
    final_npz = out_dir / f'{eid}.npz'
    tmp_npz = out_dir / f'.{eid}.{os.getpid()}.tmp.npz'
    np.savez_compressed(tmp_npz, rgb=rgb, depth=depth16, valid=valid,
                        edge=edges, K=K.astype(np.float32), T_wc=Twc.astype(np.float32),
                        midpoint_times=times, cache_frame_indices=indices,
                        source_camera_indices=(indices*5))
    os.replace(tmp_npz, final_npz)
    quant_abs = np.abs(depth16.astype(np.float32)[valid]-depth32[valid])
    receipt = {'id': eid, 'split': split, 'class': row['setting_class'],
        'scene': row.get('scene') or row.get('roster_scene') or row.get('asset_key'),
        'asset_key': row.get('asset_key'), 'cache_frames': indices.tolist(),
        'source_camera_indices': (indices*5).tolist(), 'image_shape': list(rgb.shape),
        'depth_shape': list(depth16.shape), 'depth_dtype': 'float16',
        'depth_units': 'meters, optical-axis Z', 'invalid_encoding': 'depth=0 with valid=false',
        'valid_fraction': float(valid.mean()), 'edge_flag_definition':
        '4-neighbor depth jump > max(0.02m, 2% of nearer Z), or valid/invalid boundary',
        'float16_quantization_abs_error_m': {'max': float(quant_abs.max()) if len(quant_abs) else 0,
                                               'p99': float(np.percentile(quant_abs,99)) if len(quant_abs) else 0},
        'K_128x96': K.tolist(), 'renderer_focal_check_px': float(focal_render),
        'cached_rgb_sha256': sha256(cache_path), 'cached_rgb_source': str(cache_path), 'image_modality': 'cached grayscale from blurred RGB',
        'metadata_source': source_receipt, 'scene_geometry': str(scene_path),
        'scene_truth': scene_truth_check(row, ep), 'labels': str(final_npz),
        'label_sha256': sha256(final_npz), 'renderer_output': 'Depth only; no regenerated RGB'}
    return receipt


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=1, help='maximum flights to render')
    ap.add_argument('--split', choices=('train','val'), default='train')
    ap.add_argument('--per-class', type=int, default=0, help='select this many flights per class')
    ap.add_argument('--manifest', type=Path, default=OUT/'manifest_v2.json')
    ap.add_argument('--status', type=Path, default=OUT/'batch_status.json')
    a = ap.parse_args()
    if a.limit < 1 or a.limit > 32 or a.per_class < 0 or a.per_class > 32:
        raise SystemExit('--limit must be [1,32] and --per-class [0,32]')
    DEPTH_OUT.mkdir(parents=True, exist_ok=True)
    manifest=json.loads(a.manifest.read_text())
    if manifest.get('version') != 2 or not manifest.get('val_asset_disjoint'):
        raise RuntimeError('v2 asset-disjoint manifest required; refusing render')
    tr=manifest['train_membership']; va=manifest['val_membership']
    if set(r['asset_key'] for r in tr)&set(r['asset_key'] for r in va):
        raise RuntimeError('train/validation asset overlap; refusing render')
    chosen=tr if a.split=='train' else va
    # Hydrate TRAIN roster rows with canonical HF manifest field names.
    if a.split=='train':
        chosen=[{**r,'setting_class':r['class'],'path':r['source_path'],
                 'bytes':r['archive_bytes'],'sha256':r['archive_sha256'],
                 'split':'train'} for r in chosen]
    if a.per_class:
        selected=[]
        for cls in ('forest','room','warehouse'):
            group=[r for r in chosen if r['setting_class']==cls]
            if len(group)<a.per_class:
                raise RuntimeError(f'{a.split}: class {cls} has {len(group)}, requested {a.per_class}')
            selected.extend(group[:a.per_class])
        if len(selected)>a.limit:
            raise RuntimeError('--limit is smaller than requested per-class selection')
    else:
        selected=chosen[:a.limit]

    # Existing capacity gate is a hard prerequisite even for this small materialization.
    gate = os.popen(f"{sys.executable} {PROJECT}/research/stage1_20261128/storage/capacity_gate.py check").read().strip()
    if not gate.startswith('OK:'):
        raise RuntimeError(f'capacity gate did not pass: {gate}')
    # Reuse the existing pure-Python metadata client without altering sim dependencies.
    sys.path.append(str(ROOT/"venv-teacher/lib/python3.12/site-packages"))
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    remote_total = [0]
    status = {'status':'running', 'pid':os.getpid(), 'started_unix':time.time(),
        'manifest':str(a.manifest), 'split':a.split, 'planned_train':len(tr), 'planned_val':len(va),
        'render_limit':a.limit, 'rendered':[], 'range_bytes':0,
        'range_caps':{'per_archive':PER_ARCHIVE_RANGE_CAP,'global':REMOTE_GLOBAL_RANGE_CAP},
        'capacity_gate':gate, 'test745_opened':False, 'model_training':False}
    atomic_json(a.status, status)
    # Scene key group iteration avoids repeated initialization if --limit is raised.
    groups = defaultdict(list)
    for r in selected: groups[r['asset_key']].append(r)
    try:
        for scene_key in sorted(groups):
            for row in groups[scene_key]:
                eid = row['id']
                receipt_path = DEPTH_OUT / f'{eid}.json'
                npz_path = DEPTH_OUT / f'{eid}.npz'
                if receipt_path.is_file() and npz_path.is_file():
                    prev = json.loads(receipt_path.read_text())
                    if prev.get('label_sha256') == sha256(npz_path):
                        status['rendered'].append(prev); continue
                if a.split=='train': ep, source = remote_episode(row, fs, remote_total)
                else: ep, source = local_val_episode(row)
                source['range_bytes_total'] = remote_total[0]
                receipt = render_train(row, ep, source, DEPTH_OUT, a.split)
                atomic_json(receipt_path, receipt)
                status['rendered'].append(receipt); status['range_bytes'] = remote_total[0]
                atomic_json(a.status, status)
        status['status'] = 'complete'
    except Exception as e:
        status['status'] = 'failed'; status['error'] = repr(e)
        raise
    finally:
        status['range_bytes'] = remote_total[0]
        status['finished_unix'] = time.time()
        atomic_json(a.status, status)
    print(json.dumps({'status':status['status'],'rendered':[x['id'] for x in status['rendered']],
                      'range_bytes':remote_total[0],'manifest':str(a.manifest)}, indent=2))


if __name__ == '__main__':
    main()
