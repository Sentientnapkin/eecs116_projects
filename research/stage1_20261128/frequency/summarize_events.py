#!/usr/bin/env python3
"""Summarize local launch/completion telemetry and scores compactly."""
import json,re,statistics
from pathlib import Path
F=Path(__file__).resolve().parent; E=F/'evals'
out={'status':'diagnostic_gate_complete','full_sliding_inference':'not_implemented','screen_expanded':False,
     'baseline_sha256':'1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8',
     'parity':{'forest_baseline_ate_m':0.31793105061083277,'forest_instrumented_ate_m':0.31793105061083277,
               'estimate_tum_and_twist_bit_identical':True},'arms':{}}
for arm in ('baseline','p5','p1'):
 folder=next((E/arm/'runner').glob(f'{arm}-*'))
 scores={r['episode']:r for r in json.loads((folder/'scores.json').read_text())['rows']}
 flights=[]
 for ep,r in sorted(scores.items()):
  log=next((folder/ep/'report/logs').glob('*/stderr.txt')).read_text(errors='replace')
  launches=[]; done=[]
  for line in log.splitlines():
   if 'FREQ event=launch' in line:
    d=dict(re.findall(r'(\w+)=([^ ]+)',line));launches.append((int(d['id']),float(d['arrival_s'])))
   elif 'FREQ event=complete' in line:
    d=dict(re.findall(r'(\w+)=([^ ]+)',line));done.append((int(d['id']),float(d['arrival_s']),int(d['updates'])))
  periods=[b[1]-a[1] for a,b in zip(launches,launches[1:]) if b[1]-a[1]<2.0]
  starts=dict(launches);lat=[t-starts[i] for i,t,_ in done if i in starts]
  flights.append({'episode':ep,'ate_m':r['ate_full'],'peak_fuel':r['peak_fuel_per_frame'],
   'launches':len(launches),'completed_predictions':len(done),'velocity_updates':sum(x[2] for x in done),
   'median_launch_period_frames':round(statistics.median(periods)/.05,2) if periods else None,
   'median_completion_latency_s':round(statistics.median(lat),3) if lat else None})
 out['arms'][arm]={'flights':flights,'mean_ate_m':round(statistics.mean(x['ate_m'] for x in flights),6)}
(F/'status.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
