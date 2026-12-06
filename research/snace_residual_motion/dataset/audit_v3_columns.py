#!/usr/bin/env python3
"""Audit all appended globals and live-track columns in a finalized v3 export."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def summarize(values):
    return dict(min=float(values.min()), max=float(values.max()),
                mean=float(values.mean()), std=float(values.std()),
                pct_nonzero=float(100 * np.count_nonzero(values) / values.size))


def audit(root):
    schema = json.loads((root / 'v3_features.json').read_text())
    manifest = json.loads((root / 'post_a2_manifest_v3.json').read_text())
    results = {}
    for split in ('val90', 'train'):
        globals_, tracks = [], []
        pairs = list(zip(manifest[split], manifest[split + '_tracks'], strict=True))
        for gp, tp in pairs if split == 'val90' else pairs[:1]:
            with np.load(gp, allow_pickle=False) as g, np.load(tp, allow_pickle=False) as t:
                np.testing.assert_array_equal(g['endpoint_ns'], t['endpoint_ns'])
                globals_.append(g['global_features'])
                tracks.append(t['tracks'][t['track_mask'].astype(bool)])
        g, t = np.concatenate(globals_), np.concatenate(tracks)
        if not np.isfinite(g).all() or not np.isfinite(t).all():
            raise ValueError(f'{split}: nonfinite values')
        results[split] = {
            'global': {c['name']: summarize(g[:, c['index']]) for c in schema['global_features'][31:]},
            'tracks': {c['name']: summarize(t[:, c['index']]) for c in schema['track_features']},
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--require-health', action='store_true')
    args = parser.parse_args()
    results = audit(args.root)
    args.out.write_text(json.dumps(results, indent=2) + '\n')
    for split, parts in results.items():
        for fields in parts.values():
            for name, stats in fields.items():
                print(split, name, *(f'{v:.6g}' for v in stats.values()))
    health = ('log1p_win_att', 'log1p_win_used', 'log1p_win_gate', 'log1p_win_tri_success',
              'win_acceptance_rate', 'win_gate_rejection_rate', 'win_tri_success_rate',
              'win_nis_mean', 'win_nis_p90')
    if args.require_health:
        for split, parts in results.items():
            for name in health:
                if parts['global'][name]['pct_nonzero'] <= 0:
                    raise SystemExit(f'{split}: dead visual-health column {name}')
            for name in ('age_vision_cycles', 'gyro_comp_flow_du', 'gyro_comp_flow_dv',
                         'gyro_comp_flow_magnitude'):
                fields = parts['tracks']
                if fields[name]['pct_nonzero'] <= 0:
                    raise SystemExit(f'{split}: dead track column {name}')


if __name__ == '__main__':
    main()
