#!/usr/bin/env python3
"""Host-scheduled bounded process-noise SD multipliers, copy of production only.
JSON list of [camera timestamp seconds, multiplier], held until next event.
Controls are delayed until the first camera step strictly after receipt, so no
post-vision prediction influences propagation earlier in its own frame.
"""
import argparse,json,subprocess,sys,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[3]; H=Path(__file__).resolve().parent;S=R.parent
p=argparse.ArgumentParser();p.add_argument('--flight',required=True);p.add_argument('--controls',type=Path);p.add_argument('--name',default='unit');a=p.parse_args()
values=json.loads(a.controls.read_text()) if a.controls else []
assert all(len(x)==2 and .5<=x[1]<=2 for x in values) and all(values[i][0]<values[i+1][0] for i in range(len(values)-1))
w=H/'noise_runs'/a.flight/a.name;w.mkdir(parents=True,exist_ok=True);src=w/'src'
subprocess.run([sys.executable,str(R/'research/translation_epoch74_vsc/fusion/build.py'),str(src),'--base','snace_vsc'],check=True,stdout=subprocess.DEVNULL)
p=src/'solution.c';s=p.read_text();mark='#define ACCEL_NOISE 0.28'
assert s.count(mark)==1
header='static double adaptive_accel_sd = 1.0;\nstatic const double control[][2] = {'+','.join('{%.17g,%.17g}'%tuple(v) for v in values)+(',{0,1}' if values else '{0,1}')+'};\n#define CONTROL_COUNT '+str(len(values))+'\n'
s=s.replace(mark,header+mark)
old='q_v = ACCEL_NOISE * ACCEL_NOISE * cp_q;';assert s.count(old)==1;s=s.replace(old,'q_v = (ACCEL_NOISE * adaptive_accel_sd) * (ACCEL_NOISE * adaptive_accel_sd) * cp_q;')
old='q_v = (ACCEL_NOISE * dt) * (ACCEL_NOISE * dt);';assert s.count(old)==1;s=s.replace(old,'q_v = (ACCEL_NOISE * adaptive_accel_sd * dt) * (ACCEL_NOISE * adaptive_accel_sd * dt);')
old='    dt_frame_time = t;';assert s.count(old)==1
s=s.replace(old,old+'\n    adaptive_accel_sd=1.0; for(int k=0;k<CONTROL_COUNT;k++) { if(control[k][0] < t-1e-9) adaptive_accel_sd=control[k][1]; else break; }')
p.write_text(s);b=w/'build';config=['cmake','-S',str(src),'-B',str(b),f'-DCMAKE_TOOLCHAIN_FILE={S}/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake','-DVIOBENCH_NATIVE_DIR=/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native']
for cmd in (config,['cmake','--build',str(b),'--parallel','1']):subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
pool=w/'pool';pool.mkdir(exist_ok=True);link=pool/(a.flight+'.zip')
if not link.exists():link.symlink_to(S/'gen3/out/keep'/(a.flight+'.zip'))
sys.path.insert(0,str(R));from research.single_model.run_variant import run_guest_fast
score=run_guest_fast(b/'solution.wasm',pool,w/'scores',workers=1,name='noise');row=json.loads(score.read_text())['rows'][0];assert row.get('completed') and not row.get('failure') and not row.get('filled_full',0),row
receipt={'flight':a.flight,'control_count':len(values),'control_sha256':hashlib.sha256(a.controls.read_bytes()).hexdigest() if a.controls else None,'limits':[.5,2],'scope':'propagation q_v only; post-vision controls effective on later camera step','row':row,'wasm_sha256':hashlib.sha256((b/'solution.wasm').read_bytes()).hexdigest()};(w/'result.json').write_text(json.dumps(receipt,indent=2)+'\n');print(a.flight,row['ate_full'],flush=True)
