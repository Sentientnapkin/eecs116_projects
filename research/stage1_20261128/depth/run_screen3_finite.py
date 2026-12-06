import os,json,hashlib,shutil,subprocess,sys,csv
from pathlib import Path
import numpy as np
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); G=Path('/data/backups/rganapa/Sebastian/gen3'); D=ROOT/'research/stage1_20261128/depth'; I3=G/'research/i3'; OUT=D/'measurement_runs_screen3'; OUT.mkdir(exist_ok=True); pool=D/'pool_screen3'; CM=ROOT/'research/single_model/linejac/CMakeLists.txt'; TOOL='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'; NAT='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'; BASE=(I3/'builds/r4_clone_control/flags.txt').read_text().strip(); episodes=['s3v3va-ro-9300005','s3v3va-wa-9300305','s3v3va-fo-9300457']; env=os.environ.copy(); env['PATH']='/data/backups/rganapa/Sebastian/venv-teacher/bin:/usr/local/cuda/bin:'+env.get('PATH','')
sys.path.insert(0,str(ROOT)); from research.single_model import run_variant as RV
source=(D/'builds/r4_depth_oracle.c').read_text()
for ep in episodes:
 print('TABLE',ep,flush=True); z=np.load(D/f'out/{ep}_depth320.npz'); dep=z['depth'].astype(np.float32); valid=z['valid']; nf,h,w=dep.shape; centres={}
 for line in (D/f'track_depth_trace_{ep}.txt').read_text().splitlines():
  if not line.startswith('DTR '):continue
  t=line.split(); fr=int(t[1]); x=int(np.rint((float(t[5])+.5)*.5-.5)); y=int(np.rint((float(t[6])+.5)*.5-.5)); centres.setdefault(fr,set()).add((x,y))
 entries={}
 for fr,pts in centres.items():
  for cx,cy in pts:
   for y in range(max(0,cy-2),min(h-1,cy+3)):
    for x in range(max(0,cx-2),min(w-1,cx+3)):
     if not valid[fr,y:y+2,x:x+2].all():continue
     patch=dep[fr,y:y+2,x:x+2]
     if not np.isfinite(patch).all() or (patch<=0).any():continue
     z0=float(dep[fr,y,x])
     if float(patch.max()-patch.min())>max(.03,.01*z0):continue
     key=(fr*h+y)*w+x; entries[key]=(x*1000,y*1000,round(z0*1000))
 b=D/'builds/variants'/('screen3_'+ep); work=b/'src'; work.mkdir(parents=True,exist_ok=True); shutil.copy(CM,work/'CMakeLists.txt'); (work/'solution.c').write_text(source); header=work/'depth_table.h'
 with header.open('w') as f:
  f.write('typedef struct { unsigned int key; unsigned int uq; unsigned int vq; unsigned short zmm; } Stage1DepthEntry;\nstatic const Stage1DepthEntry stage1_depth_entries[] = {\n')
  for key,(uq,vq,zm) in sorted(entries.items()):f.write(f'{{{key}u,{uq}u,{vq}u,{zm}u}},\n')
  f.write('};\n#define STAGE1_DEPTH_ENTRY_COUNT (sizeof(stage1_depth_entries)/sizeof(stage1_depth_entries[0]))\n')
 flags=BASE+' DEPTH_ORACLE_ON=1 DEPTH_USE=1 DEPTH_TRACE=0 DEPTH_SIGMA_FRAC=0.10 DEPTH_SIGMA_MIN=0.005'; (b/'flags.txt').write_text(flags+'\n'); cfg=['cmake','-S',str(work),'-B',str(b/'build'),f'-DCMAKE_TOOLCHAIN_FILE={TOOL}',f'-DVIOBENCH_NATIVE_DIR={NAT}',f'-DCMAKE_C_FLAGS={" ".join("-D"+x for x in flags.split())}']
 for cmd in (cfg,['cmake','--build',str(b/'build')]):
  p=subprocess.run(cmd,capture_output=True,text=True,env=env)
  if p.returncode:raise RuntimeError(ep+' build failed: '+p.stdout[-3000:]+' '+p.stderr[-3000:])
 wasm=b/'solution.wasm'; shutil.copy(b/'build/solution.wasm',wasm); sha=hashlib.sha256(wasm.read_bytes()).hexdigest(); print('BUILT',ep,'entries',len(entries),'sha',sha,flush=True)
 sp=RV.run_guest_fast(wasm,pool,OUT,workers=1,name='screen3_finite10_'+ep); scores=json.loads(sp.read_text()); rows={r['episode']:r for r in scores['rows']}; logpath=sp.parent/ep/'report/logs'; logs=list(logpath.glob('*/stderr.txt')); txt=logs[0].read_text(errors='replace') if logs else ''; import re; m=re.search(r'DROW\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)',txt)
 print('RESULT',ep,json.dumps({'ATE':rows[ep].get('ate_full'),'DROW':[int(v) for v in m.groups()] if m else None,'log':str(logs[0]) if logs else None}),flush=True)
 # Append machine-readable row; one run evaluates all episodes using this flight's embedded table (other labels intentionally miss).
 if not (D/'screen3_finite10_runs.json').exists(): (D/'screen3_finite10_runs.json').write_text('[]')
 arr=json.loads((D/'screen3_finite10_runs.json').read_text()); arr.append({'embedded_table_episode':ep,'header_entries':len(entries),'sha256':sha,'scores':str(sp),'ate_rows':scores['rows'],'DROW':[int(v) for v in m.groups()] if m else None,'stderr':str(logs[0]) if logs else None}); (D/'screen3_finite10_runs.json').write_text(json.dumps(arr,indent=2)+'\n')
