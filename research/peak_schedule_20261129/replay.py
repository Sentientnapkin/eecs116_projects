#!/usr/bin/env python3
"""Counterfactual cost-only scheduling on exact r2 instrumentation traces.
Shift each recorded frame's network cost by one frame, without changing other
costs. This is a boundless oracle thought experiment, not a causal simulation.
"""
import json
from pathlib import Path
import numpy as np
root=Path('research/fuel_frontier_round3/frames')
rows=[]
for p in sorted(root.glob('*.npz')):
 d=np.load(p); total=d['tot']; s=d['seg']; net=s[:,17]; detect=s[:,31]; update=s[:,41]+s[:,43]
 shift=total-net+np.r_[0,net[:-1]]
 # costs shifted off the end of trace are retained in an extra frame
 shift=np.r_[shift,net[-1]]
 i=int(np.argmax(total)); j=int(np.argmax(shift))
 rows.append(dict(id=p.stem,baseline_instrumented_peak=int(total[i]),baseline_frame=i,net_at_peak=int(net[i]),detect_at_peak=int(detect[i]),update_at_peak=int(update[i]),shifted_instrumented_peak=int(shift[j]),shifted_frame=j,network_frames=int(np.count_nonzero(net)),net_fuel_total=int(net.sum())))
out={'method':'Shift measured entire network interval by exactly one frame; preserve measured non-network costs; append final network work. Offline upper-bound thought experiment; changing execution can change future trajectories and governor decisions. Includes profiling overhead.','rows':rows,'baseline_peak':max(x['baseline_instrumented_peak'] for x in rows),'shifted_peak':max(x['shifted_instrumented_peak'] for x in rows)}
Path('research/peak_schedule_20261129/replay.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
