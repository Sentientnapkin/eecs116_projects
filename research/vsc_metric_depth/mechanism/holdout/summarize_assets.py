#!/usr/bin/env python3
"""Report frozen policy effects with paired resampling by asset."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

here=Path(__file__).resolve().parent


def main():
    data=json.loads((here/'summary.json').read_text())
    rows=data['flights']
    if len(rows)!=data['expected']:
        raise RuntimeError(f'confirmation still incomplete: {len(rows)}/{data["expected"]}')
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        groups[row['cohort']['asset_key']].append(i)
    assert len(groups)==4 and {len(ids) for ids in groups.values()}=={3}
    assets=list(groups)
    idx=np.array(list(groups.values()))
    rnd=np.random.default_rng(116)
    sample=rnd.integers(0,len(assets),size=(10000,len(assets)))
    out={'episodes':len(rows), 'assets':len(groups),
         'activated':sum(row['geometry']['enabled'] for row in rows),
         'gate_by_scene':{
             scene:sum(row['geometry']['enabled'] and row['cohort']['setting_class']==scene
                       for row in rows) for scene in ('forest','warehouse')},
         'arms':{}}
    base=np.array([r['scores']['off']['ate_m'] for r in rows])
    active=np.array([r['geometry']['enabled'] for r in rows])
    for arm,stat in data['summary'].items():
        delta=np.array([r['scores'][arm]['ate_m'] for r in rows])-base
        asset_delta=delta[idx].mean(axis=1)
        resampled=asset_delta[sample].mean(axis=1)
        out['arms'][arm]={**stat,
            'paired_asset_bootstrap_95_ci_m':np.quantile(resampled,[.025,.975]).tolist(),
            'mean_delta_m_given_active':float(delta[active].mean()) if active.any() else None,
            'asset_mean_delta_m':dict(zip(assets,asset_delta.tolist())),
        }
    (here/'asset_summary.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()
