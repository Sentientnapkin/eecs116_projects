#!/usr/bin/env python3
"""Create the balanced v3 training roster from precomputed, protected-asset exclusions.

This reads only existing development manifests and the metadata join receipt. It
never reads the frozen confirmation manifest or raw test data.
"""
import collections
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
RECEIPT = H.parents[1] / 'stage2_translation_full/metadata_join_receipt.json'
SEED = 'snace-v3-train384-11603'


def main():
    previous = json.loads((H / 'manifest.json').read_text())
    val90 = json.loads((H / 'val90_manifest.json').read_text())
    records = json.loads(RECEIPT.read_text())['records']
    excluded_assets = (set(previous['excluded_protected_assets'])
                       | set(val90['excluded_confirm_rooms'])
                       | {r['asset'] for r in previous['val']}
                       | {r['asset'] for r in val90['val']})
    excluded_ids = (set(previous['excluded_protected_ids'])
                    | set(val90['excluded_confirm_ids'])
                    | {r['id'] for r in previous['val']}
                    | {r['id'] for r in val90['val']})
    buckets = collections.defaultdict(list)
    for row in previous['train']:
        fid = row['id']
        rec = records[fid]
        keys = rec['roster_environment_keys']
        asset = f"{keys['catalog']}:{keys.get('scene_variant') or keys.get('scene')}"
        if row['asset'] != asset or row['environment'] != rec['setting_class']:
            raise ValueError(f'metadata mismatch for {fid}')
        if fid in excluded_ids or asset in excluded_assets:
            continue
        if rec['split'] != 'train' or not rec['path'].startswith('raw/train/'):
            raise ValueError(f'non-training path for {fid}')
        if not rec.get('expected_sha256') or not (H / 'shards_v2/train' / f'{fid}.npz').is_file():
            continue
        buckets[row['environment']].append({
            **row, 'path': rec['path'], 'sha256': rec['expected_sha256'],
            'archive_bytes': rec['archive_bytes'],
        })
    selected = []
    for env in ('room', 'forest', 'warehouse'):
        rows = sorted(buckets[env], key=lambda r: hashlib.sha256(f"{SEED}:{r['id']}".encode()).digest())
        if len(rows) < 128:
            raise ValueError(f'{env}: only {len(rows)} eligible base shards')
        selected.extend(rows[:128])
    assert len({r['id'] for r in selected}) == 384
    assert not ({r['asset'] for r in selected} & excluded_assets)
    result = {
        'schema': 'snace-residual-train384-v3', 'seed': SEED,
        'selection': 'sha256(seed:id) order within each environment; first 128',
        'source': 'manifest.json train subset with existing shards_v2/train and matching metadata_join_receipt',
        'excluded_assets': sorted(excluded_assets),
        'counts': dict(collections.Counter(r['environment'] for r in selected)),
        'archive_bytes_sum': sum(r['archive_bytes'] for r in selected),
        'train': selected,
    }
    out = H / 'train384_manifest.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'output': str(out), 'counts': result['counts'], 'archive_bytes_sum': result['archive_bytes_sum']}))


if __name__ == '__main__':
    main()
