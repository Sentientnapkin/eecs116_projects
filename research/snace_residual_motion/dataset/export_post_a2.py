#!/usr/bin/env python3
"""Build causal post-A2 residual shards reusing cached shards_v2 and production WASM.

In post-A2 placement (immediately before write_state(out)):
  - prior_body_m[:, 0] = post-A2 displacement in post-A2 anchor-body axes
  - prior_body_m[:, 1] = constant-velocity prior in anchor-body axes
  - prior_body_m[:, 2] = pre-A2 displacement (exposing what A2 changed)
  - R_anchor_to_ref = orient[ia] @ T_imu_cam[:3,:3].T (causal post-A2 body->ref)
  - global_features adds 3 features? Keep exact F=31 features so WASM probes & schemas match!
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import quote
import numpy as np

H = Path(__file__).resolve().parent
P = H.parents[1]
ROOT = H.parents[2]
SEB = H.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(P / 'snace_residual_motion/integration'))

from output_replay import rotation
from research.single_model.run_variant import run_guest_fast


def build_post_a2_shard(fid, base_npz, est_path, zip_path, out_npz):
    est = np.loadtxt(est_path)
    with zipfile.ZipFile(zip_path) as zf:
        ep = json.loads(zf.read(f'{fid}/episode.json'))
    T = np.asarray(ep['config']['imu']['T_imu_cam']).reshape(4, 4)
    assert np.linalg.norm(T[:3, 3]) < 1e-12
    orient = rotation(est[:, 4:8])  # R_{ref <- cam}

    with np.load(base_npz, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files if k != 'images'}
    a_ns, e_ns = d['anchor_ns'], d['endpoint_ns']
    ia = np.array([int(np.argmin(np.abs(est[:, 0] - t))) for t in a_ns * 1e-9])
    ib = np.array([int(np.argmin(np.abs(est[:, 0] - t))) for t in e_ns * 1e-9])
    assert np.max(np.abs(est[ia, 0] - a_ns * 1e-9)) < 1e-6
    assert np.max(np.abs(est[ib, 0] - e_ns * 1e-9)) < 1e-6

    # Causal post-A2 anchor-body-to-ref rotation: orient[ia] @ R_{cam <- imu}
    R_post = np.matmul(orient[ia], T[:3, :3].T).astype(np.float32)
    est_d_ref = (est[ib, 1:4] - est[ia, 1:4]).astype(np.float64)
    post_body = np.einsum('nji,nj->ni', R_post, est_d_ref).astype(np.float32)

    # Rotate CV and pre-A2 priors from pre-A2 body into post-A2 anchor body via ref.
    R_pre = d['R_anchor_to_ref'].astype(np.float64)
    cv_ref = np.einsum('nij,nj->ni', R_pre, d['prior_body_m'][:, 1, :])
    pre_ref = np.einsum('nij,nj->ni', R_pre, d['prior_body_m'][:, 0, :])
    cv_post_b = np.einsum('nji,nj->ni', R_post, cv_ref).astype(np.float32)
    pre_post_b = np.einsum('nji,nj->ni', R_post, pre_ref).astype(np.float32)

    prior = np.zeros_like(d['prior_body_m'])
    prior[:, 0] = post_body
    prior[:, 1] = cv_post_b
    prior[:, 2] = pre_post_b
    mask = np.zeros_like(d['prior_mask'])
    mask[:, :3] = 1

    # Also store post-A2 global_features copy (keep F=31 schema; replace pre_vision? No, keep pre-A2 globals untouched,
    # since pre_post_b - post_body is already exposed in prior_body_m[:, 2] vs [:, 0]!).
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_suffix('.tmp.npz')
    np.savez_compressed(
        tmp,
        anchor_ns=a_ns,
        endpoint_ns=e_ns,
        global_features=d['global_features'],
        global_mask=d['global_mask'],
        prior_body_m=prior,
        prior_mask=mask,
        R_anchor_to_ref=R_post,
        gt_delta_ref_m=d['gt_delta_ref_m'],
    )
    tmp.replace(out_npz)



# v3 adds 22 bounded/physical-scale features to the existing 31 globals.
V3_EXTRA = ["log1p_win_att", "log1p_win_used", "log1p_win_gate", "log1p_win_tri_success",
            "win_acceptance_rate", "win_gate_rejection_rate", "win_tri_success_rate",
            "win_nis_mean", "win_nis_p90",
            "pm_pos_sd_x", "pm_pos_sd_y", "pm_pos_sd_z", "pm_pos_sd_norm",
            "pm_vel_sd_x", "pm_vel_sd_y", "pm_vel_sd_z", "pm_vel_sd_norm",
            "gyro_norm_mean", "gyro_norm_max", "post_speed", "a2_disagreement_m", "cv_disagreement_m"]
V3_TRACK = ["endpoint_x_normalized", "endpoint_y_normalized", "age_vision_cycles", "observation_count",
            "first_observation_x", "first_observation_y", "last_observation_x", "last_observation_y",
            "gyro_comp_flow_du", "gyro_comp_flow_dv", "gyro_comp_flow_magnitude"]


def write_v3_schema(output_dir=H):
    old = json.loads((H / 'features.json').read_text())['global_features']
    names = old + V3_EXTRA
    schema = {'version': 3, 'F': len(names),
              'global_features': [{'index': i, 'name': n} for i, n in enumerate(names)],
              'track_features': [{'index': i, 'name': n} for i, n in enumerate(V3_TRACK)],
              'track_slots': 60, 'set_16_policy': 'first 16 live slots in production order',
              'placement': 'DS_ROW and DS_TRACK after vision; DS_POST immediately before write_state after lc_step',
              'triangulation': 'successes / max(first-pass point triangulation attempts, 1)',
              'visual_acceptance': 'first-pass features that add rows to the MSCKF batch',
              'track_flow': 'last successful KLT update gyro prediction residual normalized by focal length; zero on new detections',
              'normalization': 'mean/std computed on training shards only; standard deviation floor 1e-6'}
    (output_dir / 'v3_features.json').write_text(json.dumps(schema, indent=2) + '\n')
    return schema


def build_v3_shard(fid, base_npz, est_path, zip_path, log_path, out_npz, track_npz):
    """Replay log alignment fails closed; all snapshots must precede same-frame DS_POST."""
    with np.load(base_npz, allow_pickle=False) as z:
        endpoints = z['endpoint_ns'].copy()
    rows, posts, tracks = {}, {}, {}
    for line in Path(log_path).read_text().splitlines():
        fields = line.split()
        if not fields or fields[0] not in ('DS_ROW', 'DS_POST', 'DS_TRACK'):
            continue
        typ, f = fields[0], int(fields[1])
        if typ == 'DS_ROW':
            if f in rows or f in posts: raise ValueError(f'duplicate or late DS_ROW frame {f}')
            rows[f] = np.array(fields[1:], dtype=np.float64)
            if len(rows[f]) != 57: raise ValueError(f'bad DS_ROW width {len(rows[f])}, expected 57')
        elif typ == 'DS_TRACK':
            if f not in rows or f in posts: raise ValueError(f'late or unaligned track frame {f}')
            slot = int(fields[2])
            if slot < 0 or slot >= 60 or (f, slot) in tracks: raise ValueError('bad track slot')
            vals = np.asarray(fields[3:], dtype=np.float32)
            if vals.shape != (10,): raise ValueError(f'bad DS_TRACK width {len(vals)}')
            tracks[f, slot] = vals
        else:
            if f in posts: raise ValueError(f'duplicate DS_POST {f}')
            posts[f] = np.asarray(fields[2:], dtype=np.float64)
            if posts[f].shape != (12,): raise ValueError(f'bad DS_POST width {len(posts[f])}')
    frame_by_ns = {}
    for f, row in rows.items():
        if f not in posts: raise ValueError(f'missing final DS_POST frame {f}')
        ns = round(row[2] * 1e9)
        if ns in frame_by_ns: raise ValueError('duplicate endpoint timestamp')
        frame_by_ns[ns] = f
    if len(rows) != len(endpoints) or any(int(t) not in frame_by_ns for t in endpoints):
        raise ValueError('v3 rows do not match base shard endpoints')
    frames = [frame_by_ns[int(t)] for t in endpoints]
    r = np.stack([rows[f] for f in frames])
    post = np.stack([posts[f] for f in frames])
    n = len(r)
    att, used, gate = r[:,30], r[:,31], r[:,32]
    tri_att, tri_success = r[:,55], r[:,56]
    if np.any(np.stack((att, used, gate, tri_att, tri_success)) < 0) or np.any(tri_success > tri_att):
        raise ValueError('invalid visual counts')
    psd, vsd = post[:,6:9], post[:,9:12]
    # Post-A2 displacement and its comparison priors are generated from the exact output TUM.
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    track_npz.parent.mkdir(parents=True, exist_ok=True)
    scratch = out_npz.with_name(out_npz.stem + '.building.npz')
    try:
        build_post_a2_shard(fid, base_npz, est_path, zip_path, scratch)
        with np.load(scratch, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        prior = d['prior_body_m']
        ext = np.column_stack((np.log1p(att), np.log1p(used), np.log1p(gate), np.log1p(tri_success),
              used / np.maximum(att, 1), gate / np.maximum(att, 1), tri_success / np.maximum(tri_att, 1),
              r[:,51], r[:,52], psd, np.linalg.norm(psd,axis=1), vsd, np.linalg.norm(vsd,axis=1),
              r[:,40], r[:,53], np.linalg.norm(post[:,3:6],axis=1),
              np.linalg.norm(prior[:,0] - prior[:,2],axis=1), np.linalg.norm(prior[:,1] - prior[:,0],axis=1)))
        d['global_features'] = np.column_stack((d['global_features'], ext)).astype(np.float32)
        d['global_mask'] = np.column_stack((d['global_mask'], np.ones((n, len(V3_EXTRA)), np.uint8)))
        if d['global_features'].shape != (n, 31 + len(V3_EXTRA)): raise ValueError('feature dimension mismatch')
        ts = np.zeros((n, 60, len(V3_TRACK)), np.float32)
        mask = np.zeros((n, 60), np.uint8)
        index = {f:i for i,f in enumerate(frames)}
        for (f, slot), vals in tracks.items():
            i = index[f]
            ts[i, slot, :10] = vals
            ts[i, slot, 10] = np.linalg.norm(vals[8:10])
            mask[i, slot] = 1
        for name, array in d.items():
            if not np.isfinite(array).all(): raise ValueError(f'nonfinite {name}')
        if not np.isfinite(ts).all(): raise ValueError('nonfinite tracks')
        temp_track = track_npz.with_suffix('.tmp.npz')
        np.savez_compressed(temp_track, endpoint_ns=endpoints, tracks=ts, track_mask=mask)
        temp_global = out_npz.with_suffix('.tmp.npz')
        np.savez_compressed(temp_global, **d)
        temp_track.replace(track_npz)
        temp_global.replace(out_npz)
    finally:
        scratch.unlink(missing_ok=True)


def process_train_one(row, rec, headers):
    fid = row['id']
    out_npz = H / 'post_a2_shards_v2/train' / f'{fid}.npz'
    if out_npz.is_file():
        return fid, 'cached'
    base_npz = H / 'shards_v2/train' / f'{fid}.npz'
    if not base_npz.is_file():
        return fid, 'missing_base'
    work = H / 'post_a2_staging' / fid
    work.mkdir(parents=True, exist_ok=True)
    arc = work / f'{fid}.zip'
    try:
        local = SEB / 'gen3/out/keep' / f'{fid}.zip'
        if local.is_file():
            arc.symlink_to(local)
        else:
            url = 'https://huggingface.co/datasets/SentientNapkin/viobench-stage3/resolve/main/' + quote(row['path'])
            tmp = arc.with_suffix('.part')
            h = hashlib.sha256()
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as resp:
                with tmp.open('wb') as f:
                    while b := resp.read(4 * 1024 * 1024):
                        f.write(b)
                        h.update(b)
            expected = rec[fid].get('expected_sha256')
            if expected and h.hexdigest() != expected:
                raise ValueError('sha256 mismatch')
            tmp.replace(arc)
        score = run_guest_fast(H / 'src/out/solution.wasm', work, work / 'runs', workers=1, name='post_a2')
        r0 = json.loads(score.read_text())['rows'][0]
        if not r0.get('completed') or r0.get('failure') or r0.get('filled_full', 0):
            raise RuntimeError(str(r0))
        est_path = next((score.parent / fid / 'report/logs').glob('*/estimate.tum'))
        build_post_a2_shard(fid, base_npz, est_path, arc, out_npz)
        return fid, 'ok'
    except Exception as e:
        return fid, f'ERROR {type(e).__name__}: {e}'
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TMPDIR='/tmp')
    p = argparse.ArgumentParser()
    p.add_argument('--limit', type=int, default=256)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()

    # 1. Export all 82 val90 post-A2 shards instantly from cached runs/val90_prod.
    val_m = json.loads((H / 'val90_manifest.json').read_text())
    for r in val_m['val']:
        fid = r['id']
        out_npz = H / 'post_a2_shards_v2/val90' / f'{fid}.npz'
        if not out_npz.is_file():
            est_path = next((H / 'runs/val90_prod' / fid / 'val90-c507e6b3' / fid / 'report/logs').glob('*/estimate.tum'))
            build_post_a2_shard(fid, H / 'shards_v2/val90' / f'{fid}.npz', est_path, H / 'val90_pool' / f'{fid}.zip', out_npz)
    print(f'val90 post-A2 ready: {len(val_m["val"])}', flush=True)

    # 2. Export train post-A2 shards up to --limit.
    m = json.loads((H / 'manifest.json').read_text())
    rec = json.loads((P / 'stage2_translation_full/metadata_join_receipt.json').read_text())['records']
    rows = m['train'][:args.limit]
    tokenfile = Path.home() / '.cache/huggingface/token'
    token = tokenfile.read_text().strip() if tokenfile.exists() else ''
    headers = {'Authorization': f'Bearer {token}'} if token else {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_train_one, r, rec, headers) for r in rows]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            fid, st = f.result()
            if st != 'cached' or i % 50 == 0 or i == len(rows):
                print(json.dumps({'done': i, 'total': len(rows), 'id': fid, 'status': st}), flush=True)

    # Write manifest for post-A2 training.
    tr_paths = [str(H / 'post_a2_shards_v2/train' / f"{r['id']}.npz") for r in rows if (H / 'post_a2_shards_v2/train' / f"{r['id']}.npz").is_file()]
    va_paths = [str(H / 'post_a2_shards_v2/val90' / f"{r['id']}.npz") for r in val_m['val']]
    (H / 'post_a2_manifest.json').write_text(json.dumps({'train': tr_paths, 'val': va_paths}, indent=2) + '\n')
    print(f'post_a2_manifest.json written: train={len(tr_paths)}, val={len(va_paths)}', flush=True)


if __name__ == '__main__':
    main()
