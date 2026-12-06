#!/usr/bin/env python3
"""Read-only replay of the production label builder using cached metadata only.

This module never writes production data, makes HTTP requests, or accesses TEST.
"""
import concurrent.futures
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

FULL = Path(__file__).resolve().parents[1] / 'stage2_translation_full'
PIPELINE = FULL / 'data_pipeline.py'


def load_pipeline():
    spec = importlib.util.spec_from_file_location('parallel_replay_pipeline', PIPELINE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_cached(row, source_rec, pinned_pipeline_hash):
    """Build bytes from a verified cached source; no writes and no network."""
    p = load_pipeline()
    if p.sha(PIPELINE) != pinned_pipeline_hash:
        raise RuntimeError('production pipeline source changed')
    builder = p.load_builder()
    eid, split = row['id'], row['split']
    meta = FULL / 'metadata' / split / f'{eid}.metadata.zip'
    source_receipt = FULL / 'metadata' / split / f'{eid}.source.json'
    cr = json.loads(source_receipt.read_text())
    cache_hash = p.sha(Path(row['cache_path']))
    if (cr.get('id') != eid or cr.get('split') != split or cr.get('cache_sha256') != cache_hash
            or p.sha(meta) != cr.get('metadata_zip_sha256')
            or source_rec.get('source_hash') != cr.get('source_hash')
            or source_rec.get('metadata_zip_sha256') != cr.get('metadata_zip_sha256')):
        raise RuntimeError(f'{eid}: cached source verification failed')
    from viobench.tools.datasets.storage import read_episode
    ep = read_episode(meta, frames='none')
    cfg = ep.config if isinstance(ep.config, dict) else {}
    if eid not in (cfg.get('episode', {}).get('name'), cfg.get('meta', {}).get('flight', {}).get('id')):
        raise RuntimeError(f'{eid}: source ID mismatch')
    payload, dropped = builder.build_flight(ep, row, split)
    with np.load(row['cache_path'], allow_pickle=False) as sensor:
        rotations = np.asarray(sensor['Rcum0'], dtype=np.float32).reshape(-1, 3, 3)
    if len(rotations) != len(payload['images0']) or not np.isfinite(rotations).all():
        raise RuntimeError(f'{eid}: invalid rotations')
    intr = np.asarray(payload['calibration_K_128'], dtype=np.float64)
    if intr.shape == (4,):
        fx, fy, cx, cy = intr
        intr = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    if intr.shape != (3, 3):
        raise RuntimeError(f'{eid}: invalid intrinsics')
    payload['calibration_K_128'] = intr
    payload['input_gyro_prefix_rotation_body'] = rotations
    payload['input_gyro_prefix_provenance'] = np.array('measured gyro only; learned_c/prep2.py Rc[idx_end]; raw-frame phase0')
    out = io.BytesIO()
    np.savez_compressed(out, **payload)
    return out.getvalue(), dropped


def compare(job):
    row, rec, pipeline_hash = job
    start = time.monotonic()
    data, dropped = build_cached(row, rec, pipeline_hash)
    existing = FULL / rec['shard_path']
    actual = hashlib.sha256(data).hexdigest()
    expected = hashlib.sha256(existing.read_bytes()).hexdigest()
    if expected != rec['shard_sha256']:
        raise RuntimeError(f"{row['id']}: existing shard hash mismatch")
    if actual == expected:
        parity = True
    else:
        with np.load(io.BytesIO(data), allow_pickle=False) as a, np.load(existing, allow_pickle=False) as b:
            parity = set(a.files) == set(b.files) and all(
                np.array_equal(a[k], b[k], equal_nan=True) if a[k].dtype.kind in 'fc'
                else np.array_equal(a[k], b[k]) for k in a.files)
    return {'id': row['id'], 'byte_identical': actual == expected, 'semantic_parity': parity,
            'dropped_parity': dropped == rec['dropped_counts'], 'seconds': time.monotonic() - start}


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Verify cached production shard replay")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4],
                        choices=range(1, 9))
    parser.add_argument("--flights", type=int, default=4)
    args = parser.parse_args()
    if not max(args.workers) <= args.flights <= 64:
        parser.error("--flights must cover the largest worker pool and be at most 64")
    p = load_pipeline()
    pipeline_hash = p.sha(PIPELINE)
    records, _, hashes = p.freeze_membership()
    receipt = json.loads((FULL / 'metadata_join_receipt.json').read_text())
    if receipt['membership_sha256'] != hashes:
        raise RuntimeError('membership mismatch')
    selected = []
    for row in records['train']:
        eid = row['id']
        rec = receipt['records'].get(eid)
        if rec and rec.get('data_pipeline_sha256') == pipeline_hash and (FULL / 'metadata/train' / f'{eid}.metadata.zip').is_file() and (FULL / rec['shard_path']).is_file():
            selected.append((row, rec, pipeline_hash))
        if len(selected) == args.flights:
            break
    if len(selected) != args.flights:
        raise RuntimeError(f'need {args.flights} fully cached train examples')
    for workers in args.workers:
        start = time.monotonic()
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            result = list(pool.map(compare, selected))
        print(json.dumps({'workers': workers, 'elapsed_s': time.monotonic()-start, 'results': result}), flush=True)
        if not all(r['semantic_parity'] and r['dropped_parity'] for r in result):
            raise RuntimeError('replay mismatch')


if __name__ == '__main__':
    main()
