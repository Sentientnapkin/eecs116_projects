#!/usr/bin/env python3
"""Compare corrected native C lookup with scalar-independent Python map query."""
import json, subprocess
from pathlib import Path
import numpy as np
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); D=ROOT/'research/stage1_20261128/depth'; A=ROOT/'research/stage1_20261128/depth_fusion_audit'
import sys;sys.path.insert(0,str(ROOT));from research.stage1_20261128.dense_depth.query_dense_depth import query as query_half
def query(depth, valid, u, v):
 h,w=valid.shape
 if not np.isfinite(u+v) or u<0 or v<0 or u>=w-1 or v>=h-1:return None,'bounds'
 x,y=int(np.floor(u)),int(np.floor(v));p=depth[y:y+2,x:x+2].astype(np.float64);m=valid[y:y+2,x:x+2]
 if not bool(m.all()) or not bool(np.isfinite(p).all()) or bool((p<=0).any()):return None,'invalid'
 med=float(np.median(p));spread=float(p.max()-p.min())
 if spread>max(.03,.01*med):return None,'discontinuity'
 a,b=u-x,v-y;z=(1-a)*(1-b)*p[0,0]+a*(1-b)*p[0,1]+(1-a)*b*p[1,0]+a*b*p[1,1]
 return float(z),'hit'
EP='s3v3va-wa-9300300'; NPZ=D/'out'/(EP+'_depth320.npz'); traces=[D/'track_depth_trace.txt',D/'measurement_runs/finite10-07af9f54'/EP/'report/logs/dc7e1f94d9607a595e7d8468dab5ea0eeaae273b/stderr.txt']
with np.load(NPZ) as zf: dep=zf['depth']; valid=zf['valid']; dep.tofile('/dev/shm/stage1_depth_fusion_audit_query.bin')
rng=np.random.default_rng(116);qs=[(int(f),float(u),float(v),'random') for f,u,v in zip(rng.integers(0,1200,10000),rng.uniform(0,320,10000),rng.uniform(0,240,10000))]
for idx,p in enumerate(traces):
 for line in p.read_text(errors='replace').splitlines():
  t=line.split()
  if len(t)>=8 and t[0]=='DTR':qs.append((int(t[1]),float(t[5]),float(t[6]),'baseline' if idx==0 else 'changed'))
qfile=Path('/dev/shm/stage1_depth_fusion_audit_coords.csv');qfile.write_text(''.join(f'{f},{u:.17g},{v:.17g}\n' for f,u,v,_ in qs));exe='/dev/shm/stage1_depth_fusion_audit_query';c=A/'query_direct_check.c'
subprocess.run(['gcc','-O2',str(c),'-lm','-o',exe],check=True)
out=subprocess.run([exe,'/dev/shm/stage1_depth_fusion_audit_query.bin',str(qfile)],check=True,capture_output=True,text=True).stdout.splitlines()
if len(out)!=len(qs):raise RuntimeError('C output count mismatch')
counts={g:{k:0 for k in ('hit','bounds','invalid','discontinuity')} for g in ('random','baseline','changed')};errmax=0
for (f,u,v,g),row in zip(qs,out):
 code,val=row.split(',');code=int(code);why={0:'hit',1:'bounds',2:'invalid',3:'discontinuity'}[code];py,pywhy=query(dep[f],valid[f],u,v)
 if why!=pywhy:raise AssertionError((g,f,u,v,why,pywhy))
 counts[g][why]+=1
 if py is not None:errmax=max(errmax,abs(float(val)-py))
result={'status':'direct_native_320_C_query_matches_python','random_queries':10000,'trace_observations':{k:sum(v.values()) for k,v in counts.items() if k!='random'},'counts':counts,'max_absolute_value_error_m':errmax,'C_source':str(c),'map':str(NPZ),'note':'C and independent Python query both use direct native 320x240 coordinates and the exact middle-two median continuity gate; estimator source uses same query.'}
(A/'direct_query_parity.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
Path('/dev/shm/stage1_depth_fusion_audit_query.bin').unlink(missing_ok=True);qfile.unlink(missing_ok=True);Path(exe).unlink(missing_ok=True)
