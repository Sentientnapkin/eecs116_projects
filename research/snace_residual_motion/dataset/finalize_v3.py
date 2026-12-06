#!/usr/bin/env python3
"""Verify all v3 shards and publish a training-only normalization and readiness receipt."""
import hashlib, json, os
from pathlib import Path
import numpy as np
from export_post_a2 import write_v3_schema
H = Path(__file__).resolve().parent
OUTPUT = Path(os.environ.get('V3_DATA_ROOT', H)).resolve()

def main():
    schema = write_v3_schema(OUTPUT)
    splits = {'train': json.loads((H/'train384_manifest.json').read_text())['train'],
              'val90': json.loads((H/'val90_manifest.json').read_text())['val']}
    counts = {'train': 384, 'val90': 82}
    paths = {}
    total = np.zeros(schema['F'], np.float64)
    total2 = np.zeros(schema['F'], np.float64)
    cnt = np.zeros(schema['F'], np.int64)
    for split, rows in splits.items():
        if len(rows) != counts[split] or len({r['id'] for r in rows}) != counts[split]:
            raise ValueError(f'invalid {split} roster')
        paths[split], paths[split+'_tracks'] = [], []
        for row in rows:
            fid = row['id']
            gp = OUTPUT/'post_a2_shards_v3'/split/(fid+'.npz')
            tp = OUTPUT/'track_shards_v3'/split/(fid+'.npz')
            with np.load(gp, allow_pickle=False) as z, np.load(tp, allow_pickle=False) as t:
                for key in z.files:
                    if not np.isfinite(z[key]).all(): raise ValueError(f'{fid} {key} nonfinite')
                for key in t.files:
                    if not np.isfinite(t[key]).all(): raise ValueError(f'{fid} track {key} nonfinite')
                g, mask = z['global_features'], z['global_mask'].astype(bool)
                n = len(g)
                if g.shape != (n, schema['F']) or mask.shape != g.shape or t['tracks'].shape != (n,60,len(schema['track_features'])) or t['track_mask'].shape != (n,60):
                    raise ValueError(f'{fid} shape mismatch')
                if not np.array_equal(z['endpoint_ns'], t['endpoint_ns']): raise ValueError(f'{fid} endpoint mismatch')
                if split == 'train':
                    values = np.where(mask, g, 0).astype(np.float64)
                    total += values.sum(axis=0); total2 += (values*values).sum(axis=0); cnt += mask.sum(axis=0)
            paths[split].append(str(gp))
            paths[split+'_tracks'].append(str(tp))
    if np.any(cnt == 0): raise ValueError('no training observations for a feature')
    mean = total/cnt
    std = np.maximum(np.sqrt(np.maximum(total2/cnt - mean*mean, 0)), 1e-6)
    stats = OUTPUT/'v3_train_stats.npz'
    np.savez_compressed(stats, mean=mean.astype(np.float32), std=std.astype(np.float32), count=cnt)
    manifest = OUTPUT/'post_a2_manifest_v3.json'
    manifest.write_text(json.dumps(paths, indent=2)+'\n')
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    ready = {'pass': True, 'train_count':384, 'val_count':82,
             'manifest_sha256':digest(manifest), 'stats_sha256':digest(stats),
             'features_sha256':digest(OUTPUT/'v3_features.json'),
             'normalization_source':'training shards only', 'std_floor':1e-6}
    tmp = OUTPUT/'v3_ready.tmp.json'; tmp.write_text(json.dumps(ready, indent=2)+'\n'); os.replace(tmp,OUTPUT/'v3_ready.json')
    print(json.dumps(ready, indent=2))
if __name__ == '__main__': main()
