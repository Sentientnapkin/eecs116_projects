#!/usr/bin/env python3
"""Compare the native C implementation of the WASM depth lookup to Python."""
import json, subprocess, tempfile
from pathlib import Path
import numpy as np
from sys import path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); ST=ROOT/'research/stage1_20261128'; D=ST/'depth'; T=ST/'depth_transport'
path.insert(0,str(ROOT/'research/stage1_20261128/dense_depth'))
from query_dense_depth import query
EP='s3v3va-wa-9300300'; NPZ=D/f'out/{EP}_depth320.npz'
baseline=D/'track_depth_trace.txt'
changed=D/'measurement_runs/finite10-07af9f54/s3v3va-wa-9300300/report/logs/dc7e1f94d9607a595e7d8468dab5ea0eeaae273b/stderr.txt'
with np.load(NPZ) as zf: depth=zf['depth']; valid=zf['valid']; depth.tofile('/dev/shm/stage1_query_depth.bin')
rng=np.random.default_rng(116); qs=[(int(f),float(u),float(v),'random') for f,u,v in zip(rng.integers(0,1200,10000),rng.uniform(0,640,10000),rng.uniform(0,480,10000))]
for label,p in [('baseline_trace',baseline),('changed_trajectory',changed)]:
    for line in p.read_text(errors='replace').splitlines():
        t=line.split()
        if len(t)>=8 and t[0]=='DTR': qs.append((int(t[1]),float(t[5]),float(t[6]),label))
qfile=Path('/dev/shm/stage1_query_coords.csv'); qfile.write_text(''.join(f'{f},{u:.17g},{v:.17g}\n' for f,u,v,_ in qs))
exe='/dev/shm/stage1_depth_query_check'
subprocess.run(['gcc','-O2',str(T/'depth_query_check.c'),'-lm','-o',exe],check=True)
raw=subprocess.run([exe,'/dev/shm/stage1_query_depth.bin',str(qfile)],check=True,capture_output=True,text=True).stdout.splitlines()
if len(raw)!=len(qs): raise RuntimeError(f'C emitted {len(raw)} for {len(qs)}')
counts={k:{x:0 for x in ['hit','bounds','invalid','discontinuity']} for k in ['random','baseline_trace','changed_trajectory']}; maxabs=maxrel=0.0
for (fr,u,v,group),line in zip(qs,raw):
    code,val=line.split(','); code=int(code); name={0:'hit',1:'bounds',2:'invalid',3:'discontinuity'}[code]
    py,why=query(depth[fr],valid[fr],u,v)
    if why!=name: raise AssertionError(f'class mismatch {group} {fr} {u} {v}: C={name}, Python={why}')
    counts[group][name]+=1
    if py is not None:
        err=abs(float(val)-py); maxabs=max(maxabs,err); maxrel=max(maxrel,err/max(abs(py),1e-12))
        if err>1e-12: raise AssertionError(f'value mismatch {group} {err}')
result={'status':'native_C_matches_Python_dense_query','episode':EP,'random_queries':10000,'baseline_trace_source':str(baseline),'changed_trajectory_source':str(changed),'counts':counts,'max_abs_value_error_m':maxabs,'max_relative_value_error':maxrel,'wasm_query_source_equivalence':'same half decode, coordinate transform, all-four-corner validity, discontinuity gate, and bilinear expression as run_pilot.py'}
(T/'query_parity.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
Path('/dev/shm/stage1_query_depth.bin').unlink(missing_ok=True);qfile.unlink(missing_ok=True);Path(exe).unlink(missing_ok=True)
