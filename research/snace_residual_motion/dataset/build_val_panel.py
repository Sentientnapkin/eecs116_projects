#!/usr/bin/env python3
"""Build a 90-flight balanced multi-environment (Room/Forest/Warehouse) val panel.

Excludes confirmation flights/rooms and test splits strictly. Caches raw episode
zips under dataset/val90_pool/, runs instrumented snace_vsc and track replays, and
exports shards_v2/val90/ + track_shards_v2/val90/ + val90_manifest.json.
"""
import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import urllib.request
from pathlib import Path
from urllib.parse import quote

H = Path(__file__).resolve().parent
P = H.parents[1]
ROOT = H.parents[2]
SEB = H.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(H))

from research.single_model.run_variant import run_guest_fast
from export import export as export_base
from export_tracks import export as export_tracks


def select_panel(n_per_env=30, seed=11603):
    csv_path = next((SEB / 'tmp/hf/hub/datasets--SentientNapkin--viobench-stage3/snapshots').glob('*/manifest.csv'))
    rows = {r['id']: r for r in csv.DictReader(csv_path.open())}
    strong = SEB / 'gen3/research/round4_20261127/strong'
    confirm = {r['id'] for r in json.load((strong / 'confirm_manifest.json').open())}

    def asset_key(r):
        return f"{r['catalog']}:{r['scene_variant'] or r['scene']}"

    confirm_rooms = {
        asset_key(rows[i]) for i in confirm
        if i in rows and not asset_key(rows[i]).startswith(('orig:', 'variant:'))
    }
    s2_val = {p.stem for p in (P / 'stage2_translation_full/data/val').glob('*.npz')}
    clean = [
        r for r in rows.values()
        if r['split'] == 'val' and r['roster_version'] == '3'
        and r['quality'] != 'outside_scene'
        and r['id'] not in confirm
        and r['id'] in s2_val
        and asset_key(r) not in confirm_rooms
    ]

    rng = random.Random(seed)
    existing_val16 = {r['id'] for r in json.loads((H / 'manifest.json').read_text())['val']}

    # Rooms: 30 distinct room assets (include eligible existing val16 rooms first for continuity).
    room_pool = [r for r in clean if r['setting_class'] == 'room']
    rng.shuffle(room_pool)
    room_pool.sort(key=lambda r: 0 if r['id'] in existing_val16 else 1)
    rooms, seen_assets = [], set()
    for r in room_pool:
        ak = asset_key(r)
        if ak in seen_assets:
            continue
        seen_assets.add(ak)
        rooms.append(r)
        if len(rooms) == n_per_env:
            break

    # Forest and Warehouse: balanced across official, variant-021, variant-022.
    def pick_stratified(env, variants):
        per_v = n_per_env // len(variants)
        picked = []
        for v in variants:
            sub = [r for r in clean if r['setting_class'] == env and (r['scene_variant'] or 'official') == v]
            rng.shuffle(sub)
            picked.extend(sub[:per_v])
        if len(picked) < n_per_env:
            used = {r['id'] for r in picked}
            rem = [r for r in clean if r['setting_class'] == env and r['id'] not in used]
            rng.shuffle(rem)
            picked.extend(rem[: n_per_env - len(picked)])
        return picked

    forests = pick_stratified('forest', ['official', 'forest-021', 'forest-022'])
    warehouses = pick_stratified('warehouse', ['official', 'warehouse-021', 'warehouse-022'])

    panel = []
    for r in rooms + forests + warehouses:
        panel.append({
            'id': r['id'],
            'asset': asset_key(r),
            'environment': r['setting_class'],
            'scene_variant': r['scene_variant'] or 'official',
            'path': r['path'],
            'sha256': r['sha256'],
        })
    return panel, sorted(confirm), sorted(confirm_rooms)


def ensure_zip(row, pool_dir, headers):
    fid = row['id']
    dest = pool_dir / f'{fid}.zip'
    if dest.exists():
        return dest
    local = SEB / 'gen3/out/keep' / f'{fid}.zip'
    if local.is_file():
        dest.symlink_to(local)
        return dest
    url = 'https://huggingface.co/datasets/SentientNapkin/viobench-stage3/resolve/main/' + quote(row['path'])
    tmp = dest.with_suffix('.part')
    h = hashlib.sha256()
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as resp:
        with tmp.open('wb') as f:
            while b := resp.read(4 * 1024 * 1024):
                f.write(b)
                h.update(b)
    if row['sha256'] and h.hexdigest() != row['sha256']:
        tmp.unlink(missing_ok=True)
        raise ValueError(f'{fid}: sha256 mismatch {h.hexdigest()} != {row["sha256"]}')
    tmp.replace(dest)
    return dest


def process_one(row, pool_dir, base_runs, track_runs, headers):
    fid = row['id']
    arc = ensure_zip(row, pool_dir, headers)
    base_npz = H / 'shards_v2/val90' / f'{fid}.npz'
    track_npz = H / 'track_shards_v2/val90' / f'{fid}.npz'
    if base_npz.is_file() and track_npz.is_file():
        return fid, 'cached'

    stage = H / 'val90_staging' / fid
    stage.mkdir(parents=True, exist_ok=True)
    try:
        link = stage / f'{fid}.zip'
        if not link.exists():
            link.symlink_to(arc)
        if not base_npz.is_file():
            score = run_guest_fast(H / 'src/out/solution.wasm', stage, base_runs / fid, workers=1, name='val90')
            res_row = json.loads(score.read_text())['rows'][0]
            if not res_row.get('completed') or res_row.get('failure') or res_row.get('filled_full', 0):
                raise RuntimeError(f'base replay failed: {res_row}')
            log = next((score.parent / fid / 'report/logs').glob('*/stderr.txt'))
            export_base(fid, 'val', log, arc, base_npz)

        if not track_npz.is_file():
            score_t = run_guest_fast(H / 'track_src/out/solution.wasm', stage, track_runs / fid, workers=1, name='val90_tracks')
            res_t = json.loads(score_t.read_text())['rows'][0]
            if not res_t.get('completed') or res_t.get('failure') or res_t.get('filled_full', 0):
                raise RuntimeError(f'track replay failed: {res_t}')
            log_t = next((score_t.parent / fid / 'report/logs').glob('*/stderr.txt'))
            export_tracks(log_t, base_npz, track_npz)
        return fid, 'ok'
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def main():
    os.environ.update(
        OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        TMPDIR='/tmp',
        HF_HOME=str(SEB / 'tmp/hf'),
        HF_DATASETS_CACHE=str(SEB / 'tmp/hf/datasets'),
    )
    p = argparse.ArgumentParser()
    p.add_argument('--n-per-env', type=int, default=30)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()

    manifest_path = H / 'val90_manifest.json'
    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text())
        panel = m['val']
    else:
        panel, confirm_ids, confirm_rooms = select_panel(args.n_per_env)
        m = {
            'schema': 'snace-residual-val90-v1',
            'seed': 11603,
            'val': panel,
            'counts': dict(collections.Counter(r['environment'] for r in panel)),
            'variants': dict(collections.Counter(r['scene_variant'] for r in panel)),
            'excluded_confirm_ids': confirm_ids,
            'excluded_confirm_rooms': confirm_rooms,
            'note': 'Asset-disjoint Room, Forest, and Warehouse validation panel from v3 val; excludes confirm_manifest and test.',
        }
        manifest_path.write_text(json.dumps(m, indent=2) + '\n')
    print('Val90 manifest counts:', m['counts'], m['variants'], flush=True)

    pool_dir = H / 'val90_pool'
    pool_dir.mkdir(parents=True, exist_ok=True)
    base_runs = H / 'runs/val90_prod'
    track_runs = H / 'runs/val90_tracks'
    base_runs.mkdir(parents=True, exist_ok=True)
    track_runs.mkdir(parents=True, exist_ok=True)
    (H / 'shards_v2/val90').mkdir(parents=True, exist_ok=True)
    (H / 'track_shards_v2/val90').mkdir(parents=True, exist_ok=True)

    tokenfile = Path.home() / '.cache/huggingface/token'
    token = tokenfile.read_text().strip() if tokenfile.exists() else ''
    headers = {'Authorization': f'Bearer {token}'} if token else {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, row, pool_dir, base_runs, track_runs, headers) for row in panel]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            fid, status = fut.result()
            print(json.dumps({'done': i, 'total': len(panel), 'id': fid, 'status': status}), flush=True)


if __name__ == '__main__':
    main()
