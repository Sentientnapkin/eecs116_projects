#!/usr/bin/env python3
"""Train shared-input pilots as immutable, audited dataset stages become ready."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
DATA = HERE / 'dataset'
ROSTER = DATA / 'manifest.json'
OUT = HERE / 'pilot_runs_v2'
SHARDS = DATA / 'shards_v2'
JOBS = {
    'mlp': (3, 0, 'global_models'),
    'mixture': (0, 0, 'global_models'),
    'filter_adaptation': (1, 0, 'global_models'),
    'gru': (5, 0, 'visual_temporal'),
    'image': (4, 0, 'visual_temporal'),
}


def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def ready(rows, split):
    return [row for row in rows
            if (SHARDS / split / (row['id'] + '.npz')).is_file()]


def freeze(stage, count, deadline):
    folder = OUT / stage
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder / 'manifest.json'
    if manifest.exists():
        return manifest
    roster = json.loads(ROSTER.read_text())
    if {r['asset'] for r in roster['train']} & {r['asset'] for r in roster['val']}:
        raise ValueError('training and validation assets overlap')
    # Use the roster prefix so the early smoke membership cannot depend on download speed.
    selected = roster['train'][:count]
    while True:
        tr, va = ready(selected, 'train'), ready(roster['val'], 'val')
        atomic(folder / 'status.json', {'phase':'waiting', 'train_ready':len(tr), 'train_required':count,
                                       'val_ready':len(va), 'val_required':len(roster['val'])})
        if len(tr)==count and len(va)==len(roster['val']):
            break
        if time.monotonic()>=deadline:
            raise TimeoutError(f'{stage}: only {len(tr)}/{count} frozen training shards ready')
        time.sleep(15)
    index = {}
    for split, rows in [('train',tr),('val',va)]:
        index[split]=[str(SHARDS/split/(r['id']+'.npz')) for r in rows]
    index['membership'] = {key: [{'id':r['id'],'asset':r['asset'],'environment':r['environment']}
                                 for r in rows] for key,rows in [('train',tr),('val',va)]}
    index['scenes'] = {key:dict(Counter(r['environment'] for r in rows))
                       for key,rows in index['membership'].items()}
    atomic(manifest, index)
    return manifest


def run_model(manifest, kind, config, epochs, *, track_budget=16, run_name=None):
    gpu, slot, directory = config
    work = manifest.parent / (run_name or kind)
    work.mkdir(exist_ok=True)
    command = ['bash', str(HERE/'gpu_slot.sh'), str(gpu), str(slot), '--',
               sys.executable, '-u', str(HERE/'learning/train.py'),
               '--manifest', str(manifest), '--model-file', str(HERE/directory/'models.py'),
               '--kind', kind, '--out', str(work), '--epochs', str(epochs),
               '--sequence-length', '80', '--batch-size', '16', '--workers', '2', '--device', 'cuda',
               '--track-budget', str(track_budget)]
    if (work/'checkpoint.pt').exists():
        command.append('--resume')
    print(manifest.parent.name, kind, 'gpu', gpu, 'slot', slot, flush=True)
    with (work/'train.log').open('a') as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-minutes', type=float, default=240)
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait_minutes*60
    for stage, count, epochs in [('smoke64',64,2),('pilot768',768,5)]:
        manifest = freeze(stage, count, deadline)
        status = manifest.parent/'status.json'
        atomic(status, {'phase':'training', 'train_flights':count, 'kinds':list(JOBS)})
        with ThreadPoolExecutor(max_workers=len(JOBS)) as pool:
            jobs = {kind:pool.submit(run_model, manifest, kind, config, epochs)
                    for kind, config in JOBS.items()}
            results = {kind:job.result() for kind, job in jobs.items()}
        atomic(status, {'phase':'complete' if all(code==0 for code in results.values()) else 'failed',
                        'returncodes':results})
        if any(results.values()):
            raise SystemExit(f'{stage}: training failures {results}')


if __name__ == '__main__':
    main()
