import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
z=np.load(D/'out/s3v3va-wa-9300300_depth320.npz'); depth=z['depth'].astype(np.float32); valid=z['valid']; nf,h,w=depth.shape
centres=defaultdict(set)
for r in csv.DictReader((D/'track_depth_samples.csv').open()):
 fr=int(r['observation_frame']); x=(float(r['u_640'])+.5)*.5-.5; y=(float(r['v_480'])+.5)*.5-.5
 if 0<=fr<nf: centres[fr].add((round(x),round(y)))
entries={}
for fr, pts in centres.items():
 for cx,cy in pts:
  for y in range(max(0,cy-2),min(h-1,cy+3)):
   for x in range(max(0,cx-2),min(w-1,cx+3)):
    if not (valid[fr,y:y+2,x:x+2].all()): continue
    patch=depth[fr,y:y+2,x:x+2]
    if not np.isfinite(patch).all() or (patch<=0).any(): continue
    z0=float(depth[fr,y,x]); spread=float(patch.max()-patch.min())
    if spread>max(.03,.01*z0): continue
    key=(fr*h+y)*w+x
    entries[key]=(x*1000,y*1000,round(z0*1000))
items=sorted((key,*val) for key,val in entries.items())
p=D/'builds/depth_table.h'
with p.open('w') as f:
 f.write('/* private one-episode sparse renderer depth atlas around actual tracked pixels */\n')
 f.write('typedef struct { unsigned int key; unsigned int uq, vq; unsigned short zmm; } Stage1DepthEntry;\n')
 f.write('static const Stage1DepthEntry stage1_depth_entries[] = {\n')
 for key,uq,vq,zmm in items:f.write(f'{{{key}u,{uq}u,{vq}u,{zmm}u}},\n')
 f.write('};\n#define STAGE1_DEPTH_ENTRY_COUNT (sizeof(stage1_depth_entries)/sizeof(stage1_depth_entries[0]))\n')
summary={'entries':len(items),'baseline_centres':sum(map(len,centres.values())),'atlas_radius_px':2,'smooth_gate':'valid 2x2 neighborhood and spread <= max(0.03m, 1% depth)','header_bytes':p.stat().st_size}
(D/'depth_table_meta.json').write_text(json.dumps(summary,indent=2)+'\n'); print(summary)
# Estimate lookup coverage on already logged active runs, by actual frame/pixel keys.
keys={x[0] for x in items}
for name in ('finite10','nearhard1'):
 logs=list((D/'measurement_runs').glob(name+'-*/s3v3va-wa-9300300/report/logs/*/stderr.txt'))
 if not logs: continue
 obs=[]
 for line in logs[0].read_text(errors='replace').splitlines():
  if not line.startswith('DTR '): continue
  t=line.split(); fr=int(t[1]); xx=round((float(t[5])+.5)*.5-.5); yy=round((float(t[6])+.5)*.5-.5); obs.append((fr*h+yy)*w+xx)
 hit=sum(k in keys for k in obs); print(name,{'actual_observations':len(obs),'atlas_lookup_hits':hit,'hit_fraction':hit/max(1,len(obs))})
