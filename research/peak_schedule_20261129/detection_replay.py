#!/usr/bin/env python3
"""Idealized detector quota replay, not a prediction of the implementation.
For network-active frames, reduce observed detector cost by 50%, holding all
other recorded costs and future trajectories fixed.
"""
from pathlib import Path
import json,numpy as np
rows=[]
for p in sorted(Path('research/fuel_frontier_round3/frames').glob('*.npz')):
 d=np.load(p);t=d['tot'];s=d['seg'];v=t-np.where(s[:,17]>100000,s[:,31]//2,0);i=int(np.argmax(v));rows.append({'id':p.stem,'predicted_peak':int(v[i]),'frame':i})
out={'model':'Idealized halve detector on network-active frames; frozen trajectories and fuel except detector, includes marker overhead. This does not model actual governor cell quota.','peak':max(x['predicted_peak'] for x in rows),'rows':rows}
Path('research/peak_schedule_20261129/detection_replay.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
