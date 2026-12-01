#!/usr/bin/env python3
"""Replay one-frame whole-network deferral from measured component traces.
Uses future network cost for trigger, so only a counterfactual cost model, not implementable as-is.
"""
from pathlib import Path
import json,numpy as np
ps=sorted(Path('research/fuel_frontier_round3/frames').glob('*.npz'))
out={}
for threshold in [2200000,2400000,2600000]:
 rows=[]
 for p in ps:
  d=np.load(p); total=d['tot']; net=d['seg'][:,17]; result=total.copy(); carry=0; count=0
  for i in range(len(total)):
   if carry:
    result[i]+=carry; carry=0
   elif total[i]>threshold and net[i]>100000 and i+1<len(total):
    result[i]-=net[i];carry=net[i];count+=1
  rows.append({'id':p.stem,'peak':int(max(result)),'frame':int(np.argmax(result)),'deferrals':count})
 out[str(threshold)]={'peak':max(r['peak'] for r in rows),'rows':rows}
Path('research/peak_schedule_20261129/conditional_replay.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
