#!/usr/bin/env python3
"""Summarize completed and partial matched results without changing the run."""
import json,statistics
from pathlib import Path
H=Path(__file__).resolve().parent
out={'status':json.loads((H/'status.json').read_text())['status'],'cohorts':{}}
for cohort in ('screen','confirm'):
 folder=H/'runs'/cohort
 scores={p.parent.name:{r['episode']:r for r in json.loads(p.read_text())['rows'] if not r.get('error')} for p in folder.glob('*/scores.json')}
 if not scores:continue
 base=scores.get('control',{});result={}
 for arm,rows in scores.items():
  common=sorted(base.keys()&rows.keys());scenes={}
  for ep in common:
   a=rows[ep];b=base[ep];s=a['scene'];scenes.setdefault(s,[]).append((a,b))
  def summarize(pairs):
   keys=('ate_full','horizontal_rmse_m','vertical_rmse_m')
   return {'n':len(pairs), 'mean':{k:statistics.mean(a[k] for a,b in pairs) for k in keys},'mean_delta_vs_control':{k:statistics.mean(a[k]-b[k] for a,b in pairs) for k in keys}}
  if common:
   pairs=[(rows[e],base[e]) for e in common]
   worst=sorted(({'episode':e,'scene':rows[e]['scene'],'ate_m':rows[e]['ate_full'],'delta_vs_control_m':rows[e]['ate_full']-base[e]['ate_full']} for e in common),key=lambda x:x['delta_vs_control_m'],reverse=True)
   result[arm]={'paired_summary':summarize(pairs),'per_scene':{s:summarize(p) for s,p in scenes.items()},'worst_regressions':worst[:5],'largest_ate':sorted(worst,key=lambda x:x['ate_m'],reverse=True)[:5]}
 out['cohorts'][cohort]=result
print(json.dumps(out,indent=2))
