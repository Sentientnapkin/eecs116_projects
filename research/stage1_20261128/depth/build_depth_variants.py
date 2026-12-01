import os,json,hashlib,shutil,subprocess,sys,re
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); G=Path('/data/backups/rganapa/Sebastian/gen3'); D=ROOT/'research/stage1_20261128/depth'; I3=G/'research/i3'; OUT=D/'measurement_runs'; OUT.mkdir(exist_ok=True); pool=D/'pool'; zip_name='s3v3va-wa-9300300.zip'
BASE0=(I3/'builds/r4_clone_or0_gate/flags.txt').read_text().strip(); BASE1=(I3/'builds/r4_clone_control/flags.txt').read_text().strip()
SRC=D/'builds/r4_depth_oracle.c'; HEADER=D/'builds/depth_table.h'; CM=ROOT/'research/single_model/linejac/CMakeLists.txt'; TOOL='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'; NAT='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'; env=os.environ.copy(); env['PATH']='/data/backups/rganapa/Sebastian/venv-teacher/bin:/usr/local/cuda/bin:'+env.get('PATH','')
sys.path.insert(0,str(ROOT)); from research.single_model import run_variant as RV

def build(name,base,macros):
 b=D/'builds/variants'/name; work=b/'src'; work.mkdir(parents=True,exist_ok=True); shutil.copy(SRC,work/'solution.c'); shutil.copy(HEADER,work/'depth_table.h'); shutil.copy(CM,work/'CMakeLists.txt')
 flags=base+' '+' '.join(f'{k}={v}' for k,v in macros.items()); (b/'flags.txt').write_text(flags+'\n')
 cfg=['cmake','-S',str(work),'-B',str(b/'build'),f'-DCMAKE_TOOLCHAIN_FILE={TOOL}',f'-DVIOBENCH_NATIVE_DIR={NAT}',f'-DCMAKE_C_FLAGS={" ".join("-D"+x for x in flags.split())}']
 for cmd in (cfg,['cmake','--build',str(b/'build')]):
  q=subprocess.run(cmd,capture_output=True,text=True,env=env)
  if q.returncode: raise RuntimeError(name+' build failed:\n'+q.stdout[-5000:]+'\n'+q.stderr[-5000:])
 w=b/'solution.wasm'; shutil.copy(b/'build/solution.wasm',w); return w,flags,hashlib.sha256(w.read_bytes()).hexdigest()
def evaluate(name,w,flags,sha):
 sp=RV.run_guest_fast(w,pool,OUT,workers=1,name=name); dd=json.loads(sp.read_text()); row=dd['rows'][0]; folder=sp.parent/zip_name.removesuffix('.zip'); logs=list((folder/'report/logs').glob('*/stderr.txt')); txt=logs[0].read_text(errors='replace') if logs else ''
 m=re.search(r'DROW\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)',txt); drow=[int(x) for x in m.groups()] if m else None
 dtr=sum(1 for x in txt.splitlines() if x.startswith('DTR '))
 return {'name':name,'sha256':sha,'flags':flags,'ate_full':row.get('ate_full'),'filled_full':row.get('filled_full'),'completed':row.get('completed'),'DROW_try_hit_miss_added_applied_gate_reject_fallback':drow,'DTR_observation_rows':dtr,'scores_path':str(sp),'stderr_path':str(logs[0]) if logs else None,'wasm_path':str(w)}
# Compile-time parity gates before active depth runs.
results={}
w,fl,sha=build('or0_depth_compileout',BASE0,{'DEPTH_ORACLE_ON':1,'DEPTH_USE':1,'DEPTH_TRACE':0,'DEPTH_SIGMA_FRAC':'0.10'})
results['or0_compileout']={'sha256':sha,'expected_baseline_sha256':'1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8','hash_identical':sha=='1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8','wasm_path':str(w),'flags':fl}
if not results['or0_compileout']['hash_identical']: raise RuntimeError('OR=0 compile-out hash gate failed; refusing active depth runs')
w,fl,sha=build('or1_off_depth',BASE1,{'DEPTH_ORACLE_ON':1,'DEPTH_USE':0,'DEPTH_TRACE':0,'DEPTH_SIGMA_FRAC':'0.10'})
expected='f8131669518475085cb72bf185b83a405810eed66e244950f6fd56f0773f9aa0'
results['or1_depth_off_build']={'sha256':sha,'expected_fixedclone_control_sha256':expected,'hash_identical':sha==expected,'wasm_path':str(w),'flags':fl}
if not results['or1_depth_off_build']['hash_identical']: raise RuntimeError('OR=1 active-off source identity gate failed; refusing active depth runs')
results['or1_depth_off']=evaluate('or1_off_depth',w,fl,sha)
anchor=json.loads((D/'runs/anchor-1a169f28/scores.json').read_text())['rows'][0]
results['or1_depth_off']['anchor_ate_full']=anchor['ate_full']; results['or1_depth_off']['active_off_ate_identity']=results['or1_depth_off']['ate_full']==anchor['ate_full']
if not results['or1_depth_off']['active_off_ate_identity']: raise RuntimeError('OR=1 depth-off ATE identity failed; refusing active depth runs')
for name,frac in [('finite10',0.10),('nearhard1',0.01)]:
 w,fl,sha=build(name,BASE1,{'DEPTH_ORACLE_ON':1,'DEPTH_USE':1,'DEPTH_TRACE':1,'DEPTH_SIGMA_FRAC':frac,'DEPTH_SIGMA_MIN':'0.005'})
 results[name]=evaluate(name,w,fl,sha)
results['episode']=zip_name; results['status']='bounded_one_warehouse_measurement_pilot'; (D/'depth_measurement_status.json').write_text(json.dumps(results,indent=2)+'\n'); print(json.dumps(results,indent=2))
