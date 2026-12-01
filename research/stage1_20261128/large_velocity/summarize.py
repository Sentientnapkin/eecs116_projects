#!/usr/bin/env python3
"""Summarize completed matched 24-flight arms against the frozen SN baseline."""
import json,statistics
from pathlib import Path
F=Path(__file__).resolve().parent
P={'period1':F/'evals/screen_A160ft_period1/screen_A160ft_period1-cd25b606/scores.json',
   'period10':F/'evals/screen_A160ft_period10/screen_A160ft_period10-27555776/scores.json',
   'baseline':Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/stage1_20261128/small_cnn/evals/screen/baseline-1a169f28/scores.json')}
data={k:json.loads(p.read_text())['rows'] for k,p in P.items()}
def ate_rows(rows): return {r['episode']:r['ate_full'] for r in rows}
maps={k:ate_rows(v) for k,v in data.items()}
assert all(len(x)==24 for x in maps.values()) and set(maps['baseline'])==set(maps['period1'])==set(maps['period10'])
out={'n':24,'screen':'frozen Stage1 strong 24-flight panel','paired_episode_set_sha256':None,'arms':{}}
for k,rows in data.items():
    vals=maps[k]; by={}
    for cls,prefix in [('forest','-fo-'),('room','-ro-'),('warehouse','-wa-')]:
        subset=[v for e,v in vals.items() if prefix in e]; by[cls]={'n':len(subset),'mean_ate':statistics.mean(subset)}
    out['arms'][k]={'mean_ate':statistics.mean(vals.values()),'median_ate':statistics.median(vals.values()),
                    'by_class':by,'peak_fuel_per_frame_max':max(r['peak_fuel_per_frame'] for r in rows),
                    'mean_fuel_per_frame_p95':statistics.mean(r['p95_fuel_per_frame'] for r in rows)}
ids='\n'.join(sorted(maps['baseline']))+'\n'
import hashlib
out['paired_episode_set_sha256']=hashlib.sha256(ids.encode()).hexdigest()
for k in ('period1','period10'):
    d=[maps[k][e]-maps['baseline'][e] for e in maps['baseline']]
    out['arms'][k]['paired_delta_vs_baseline_mean']=statistics.mean(d)
    out['arms'][k]['paired_delta_vs_baseline_sd']=statistics.stdev(d)
for period in ('period1','period10'):
    st=json.loads((F/'status.json').read_text()); r=st['screen_A160ft_'+period]
    assert r['n']==24 and r['window_launches']==r['window_completions']
    assert all(v>0 for v in r['window_completions'].values())
    out['arms'][period]['window_counts']=r['window_completions']
p=F/'summary.json';t=p.with_suffix('.json.tmp');t.write_text(json.dumps(out,indent=2)+'\n');t.replace(p)
print(json.dumps(out,indent=2))
