#!/usr/bin/env python3
"""Frozen two-second depth confirmation on untouched local VAL flights."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
FOLLOWUP = WORK / 'followup'
sys.path.insert(0, str(FOLLOWUP))
from run import ROOT, PROVIDER, evaluate, sha, summarize, write_json
from diagnose import asset_key

ARMS = {
    'off': ('row10', 'off'),
    'cnn_startup': ('row30', 'cnn_startup'),
    'exact_startup': ('row30', 'exact_startup'),
    'cnn_coarse_startup': ('row30', 'coarse_startup'),
}
KEEP = ROOT.parent / 'gen3/out/keep'
META = ROOT / 'research/stage2_translation_full/metadata/val'
SEED = 'vsc-metric-depth-confirmation-116'


def load_asset(eid, archive=None):
    meta = META / (eid + '.metadata.zip')
    with zipfile.ZipFile(meta if meta.exists() else archive) as z:
        members = [name for name in z.namelist() if name.endswith('episode.json')]
        if len(members) != 1:
            raise ValueError(f'{eid}: ambiguous episode metadata')
        record = json.loads(z.read(members[0]))['meta']
    raw = record.get('flight', {}).get('glb') or record.get('spawn', {}).get('scene')
    return asset_key(raw) if raw else None


def rank(value):
    return hashlib.sha256(f'{SEED}:{value}'.encode()).hexdigest()


def select():
    membership = ROOT / 'research/stage2_depth_full/membership_full.json'
    splits = json.loads(membership.read_text())
    training = {row['asset_key'] for row in splits['train']}
    selection = {row['asset_key'] for row in splits['val']}
    original = json.loads((FOLLOWUP / 'diagnostics.json').read_text())['flights']
    tested = {row['episode'] for row in original}
    tested_assets = {row['asset_key'] for row in original}
    for kind in ('screen', 'confirm'):
        path = ROOT.parent / f'gen3/research/round4_20261127/strong/{kind}_manifest.json'
        if path.exists():
            tested.update(row['id'] for row in json.loads(path.read_text()))
    local = {path.stem: path for path in KEEP.glob('s3v3va-*.zip')}
    global_independent = defaultdict(set)
    groups = defaultdict(lambda: defaultdict(list))
    for meta in sorted(META.glob('s3v3va-*.metadata.zip')):
        eid = meta.name.removesuffix('.metadata.zip')
        if eid in tested:
            continue
        key = load_asset(eid)
        if key is None:
            continue
        scene = {'ro':'room','wa':'warehouse','fo':'forest'}.get(eid.split('-')[1])
        if scene is None:
            continue
        disjoint = key not in training | selection | tested_assets
        if disjoint:
            global_independent[scene].add(key)
        if eid in local:
            stratum = 'asset_disjoint' if disjoint else 'flight_disjoint_only'
            groups[(scene, stratum)][key].append(eid)
    rows = []
    for scene, stratum, limit in [('room','asset_disjoint',16),
                                  ('warehouse','asset_disjoint',8),
                                  ('forest','asset_disjoint',8)]:
        independent = groups[(scene, stratum)]
        used = 0
        for key in sorted(independent,key=rank)[:limit]:
            eid = min(independent[key],key=rank)
            rows.append(make_row(eid,key,scene,stratum,local,training,selection))
            used += 1
        if scene == 'room':
            continue
        fallback = groups[(scene, 'flight_disjoint_only')]
        # Spread across assets before drawing a second flight from any asset.
        ordered = [sorted(eids,key=rank) for key,eids in sorted(fallback.items(),key=lambda pair: rank(pair[0]))]
        keys = {eid:key for key,eids in fallback.items() for eid in eids}
        for i in range(max(map(len,ordered),default=0)):
            for ids in ordered:
                if used >= limit:
                    break
                if i < len(ids):
                    eid=ids[i]
                    rows.append(make_row(eid,keys[eid],scene,'flight_disjoint_only',local,training,selection))
                    used += 1
            if used >= limit:
                break
    if not rows:
        raise RuntimeError('No eligible validation episodes')
    return {'selection_rule': SEED, 'arms': ARMS, 'cutoff_s': 2, 'sigma_log_z': .30,
            'model_membership_sha256': sha(membership),
            'inventory_independent_assets': {k: len(v) for k,v in global_independent.items()},
            'locally_selected': rows}


def make_row(eid,key,scene,stratum,local,training,selection):
    return {'episode':eid,'path':str(local[eid]),'asset_key':key,'scene':scene,
            'stratum':stratum,'training_asset':key in training,'model_selection_asset':key in selection}


class StartupDepth:
    def __init__(self, cache):
        self.cache=cache
        self.cutoff=int(cache.ts[0])+2_000_000_000

    def get(self, timestamp, mode):
        if timestamp >= self.cutoff:
            return None
        depth=self.cache.get(timestamp,'exact' if mode == 'exact_startup' else 'cnn')
        if mode == 'coarse_startup':
            grid=np.median(depth.reshape(3,32,4,32),axis=(1,3))
            depth=grid.repeat(32,axis=0).repeat(32,axis=1)
        return depth


def prepare(row):
    archive=Path(row['path'])
    cache=HERE/'cache'/(row['episode']+'.npz')
    if not cache.exists() or not cache.with_suffix('.json').exists():
        subprocess.run([sys.executable,'-u',PROVIDER/'build_cache.py',archive,cache,
                        '--frames','41','--device','cuda'],check=True)
    return archive, cache


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-only',action='store_true')
    args=parser.parse_args()
    manifest_file=HERE/'manifest.json'
    if not manifest_file.exists():
        write_json(manifest_file,select())
    manifest=json.loads(manifest_file.read_text())
    rows=manifest['locally_selected']
    print('Frozen inventory:',len(rows),'flights.',manifest['inventory_independent_assets'],flush=True)
    for scene in ('room','warehouse','forest'):
        for stratum in ('asset_disjoint','flight_disjoint_only'):
            print(scene,stratum,sum(row['scene']==scene and row['stratum']==stratum for row in rows),flush=True)
    if args.manifest_only:
        return
    subprocess.run([sys.executable,ROOT/'research/stage1_20261128/storage/capacity_gate.py','check'],check=True)
    variants={arm:FOLLOWUP/'build'/arm/'out/solution.wasm' for arm in ('row10','row30')}
    hashes={arm:sha(path) for arm,path in variants.items()}
    results=[]
    with ThreadPoolExecutor(max_workers=1) as worker:
        task=worker.submit(prepare,rows[0])
        for i,row in enumerate(rows):
            archive,cache=task.result()
            if i+1 < len(rows):
                task=worker.submit(prepare,rows[i+1])
            result=evaluate(archive,cache,variants,hashes,arms=ARMS,cache_adapter=StartupDepth,
                            output_dir=HERE/'runs')
            results.append({**result,'cohort':row})
            print(f'{i+1}/{len(rows)}',row['episode'],
                  {key:round(score['ate_m'],4) for key,score in result['scores'].items()},flush=True)
            summarize(results,len(rows),arms=ARMS,output=HERE/'summary.json')
            for stratum in ('asset_disjoint','flight_disjoint_only'):
                subset=[r for r in results if r['cohort']['stratum']==stratum]
                if subset:
                    expected=sum(r['stratum']==stratum for r in rows)
                    summarize(subset,expected,arms=ARMS,output=HERE/(stratum+'.json'))


if __name__ == '__main__':
    main()
