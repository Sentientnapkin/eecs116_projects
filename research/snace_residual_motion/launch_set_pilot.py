#!/usr/bin/env python3
"""Freeze a paired base+track manifest for the first N train flights and train set_16/set_32."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np

from launch_when_ready import DATA, OUT, ROSTER, SHARDS, atomic, run_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count', type=int, default=128)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--name', default='set_128')
    p.add_argument('--budgets', type=int, nargs='+', default=[16, 32])
    p.add_argument('--gpus', type=int, nargs='+', default=[2, 6])
    args = p.parse_args()
    if len(args.budgets) != len(args.gpus):
        raise ValueError('budgets and gpus must match length')

    roster = json.loads(ROSTER.read_text())
    if {r['asset'] for r in roster['train']} & {r['asset'] for r in roster['val']}:
        raise ValueError('training and validation assets overlap')
    cohort = {'train': roster['train'][:args.count], 'val': roster['val']}
    work = OUT / args.name
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / 'manifest.json'
    while not manifest.exists():
        ready = {}
        for split, rows in cohort.items():
            ready[split] = []
            for row in rows:
                name = row['id'] + '.npz'
                base = SHARDS / split / name
                track = DATA / 'track_shards_v2' / split / name
                if base.is_file() and track.is_file():
                    ready[split].append((base, track))
        atomic(work / 'status.json', {
            'phase': 'waiting',
            'paired_train_ready': len(ready['train']),
            'paired_train_required': len(cohort['train']),
            'paired_val_ready': len(ready['val']),
        })
        if all(len(ready[k]) == len(cohort[k]) for k in cohort):
            files = {}
            for split, rows in ready.items():
                folder = work / split
                folder.mkdir(exist_ok=True)
                files[split] = []
                for base, track in rows:
                    path = folder / base.name
                    if not path.is_file():
                        with np.load(base, allow_pickle=False) as x, np.load(track, allow_pickle=False) as t:
                            np.testing.assert_array_equal(x['endpoint_ns'], t['endpoint_ns'])
                            np.savez_compressed(
                                path,
                                **{k: x[k] for k in x.files if k != 'images'},
                                tracks=t['tracks'],
                                track_mask=t['track_mask'],
                            )
                    files[split].append(str(path))
            atomic(manifest, {**files, 'membership': cohort})
        else:
            time.sleep(15)

    atomic(work / 'status.json', {'phase': 'training', 'train_flights': args.count, 'epochs': args.epochs})
    with ThreadPoolExecutor(max_workers=len(args.budgets)) as pool:
        jobs = {
            n: pool.submit(run_model, manifest, 'set', (gpu, 0, 'visual_temporal'), args.epochs,
                           track_budget=n, run_name=f'set_{n}')
            for n, gpu in zip(args.budgets, args.gpus)
        }
        codes = {str(n): job.result() for n, job in jobs.items()}
    atomic(work / 'status.json', {
        'phase': 'complete' if all(c == 0 for c in codes.values()) else 'failed',
        'returncodes': codes,
    })
    raise SystemExit(int(any(codes.values())))


if __name__ == '__main__':
    main()
