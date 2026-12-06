import json,hashlib,shutil,subprocess,sys
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); G=Path('/data/backups/rganapa/Sebastian/gen3'); D=ROOT/'research/stage1_20261128/depth'; I3=G/'research/i3'; SRC=D/'builds/r4_depth_trace.c'; BUILD=D/'builds/wasm_trace'; OUT=D/'runs'; name='r4_depth_trace'; archive=G/'out/keep/s3v3va-wa-9300300.zip'; pool=D/'pool'; pool.mkdir(exist_ok=True)
link=pool/archive.name
if not link.exists():link.symlink_to(archive)
flags=(I3/'builds/r4_clone_control/flags.txt').read_text().strip()+' DEPTH_TRACE=1'
work=BUILD/'src'; work.mkdir(parents=True,exist_ok=True); shutil.copy(SRC,work/'solution.c'); shutil.copy(ROOT/'research/single_model/linejac/CMakeLists.txt',work/'CMakeLists.txt')
tool='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'; native='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'
config=['cmake','-S',str(work),'-B',str(BUILD/'build'),f'-DCMAKE_TOOLCHAIN_FILE={tool}',f'-DVIOBENCH_NATIVE_DIR={native}',f'-DCMAKE_C_FLAGS={" ".join("-D"+x for x in flags.split())}']
env=__import__('os').environ.copy(); env['PATH']='/data/backups/rganapa/Sebastian/venv-teacher/bin:'+env.get('PATH','')
for cmd in (config,['cmake','--build',str(BUILD/'build')]):
 p=subprocess.run(cmd,capture_output=True,text=True,env=env)
 if p.returncode: raise RuntimeError(p.stdout[-4000:]+'\n'+p.stderr[-4000:])
wasm=BUILD/'solution.wasm'; shutil.copy(BUILD/'build/solution.wasm',wasm); (BUILD/'flags.txt').write_text(flags+'\n'); digest=hashlib.sha256(wasm.read_bytes()).hexdigest()
(ROOT/'research/single_model/run_variant.py')
sys.path.insert(0,str(ROOT)); from research.single_model import run_variant as RV
trace_path=RV.run_guest_fast(wasm,pool,OUT,workers=1,name=name)
anchor=G/'agents/anchors/builds/snace6e1/solution.wasm'; base_path=RV.run_guest_fast(anchor,pool,OUT,workers=1,name='anchor')
tr=json.loads(trace_path.read_text())['rows'][0]; ba=json.loads(base_path.read_text())['rows'][0]
trdir=trace_path.parent/archive.stem; badir=base_path.parent/archive.stem
logs=list((trdir/'report/logs').glob('*/stderr.txt')); assert len(logs)==1
log=logs[0].read_text(errors='replace'); lines=[x for x in log.splitlines() if x.startswith('DTR ')]
(D/'track_depth_trace.txt').write_text('\n'.join(lines)+'\n')
summary={'episode':archive.stem,'trace_wasm':str(wasm),'trace_sha256':digest,'flags':flags,'trace_ate_full':tr.get('ate_full'),'anchor_ate_full':ba.get('ate_full'),'active_off_exact_ate_identity':tr.get('ate_full')==ba.get('ate_full'),'trace_rows':len(lines),'trace_stderr':str(logs[0]),'trace_output':str(D/'track_depth_trace.txt'),'trace_run':str(trace_path),'anchor_run':str(base_path)}
(D/'track_trace_status.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))
