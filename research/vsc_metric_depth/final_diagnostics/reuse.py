#!/usr/bin/env python3
"""Count repeated anchor pixel coordinates in the existing accepted-track trace."""
from pathlib import Path
import json
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent
root=H.parent/'mechanism/telemetry'
rows={}
for path in sorted(root.glob('*/trace.npz')):
 d=np.load(path);x=d['cnn_depth_rows'];x=x[x[:,9]==1]
 # Anchor and fixed KLT anchor coordinate identify a repeated sampled anchor;
 # resolution is quantized far below a sensor pixel and is not a track ID.
 keys=[(int(r[1]),round(float(r[3]),3),round(float(r[4]),3)) for r in x]
 c=Counter(keys);exposures=Counter(int(r[1]) for r in x)
 rows[path.parent.name]={'accepted_rows':len(x),'unique_anchor_samples':len(c),'reused_samples':sum(v>1 for v in c.values()),'max_reuses':max(c.values(),default=0),'unique_exposures':len(exposures),'max_rows_per_exposure':max(exposures.values(),default=0),'batch_count':len(set(x[:,0]))}
(H/'reuse_summary.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
