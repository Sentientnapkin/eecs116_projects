import json,hashlib,shutil,subprocess,sys
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); G=Path('/data/backups/rganapa/Sebastian/gen3'); D=ROOT/'research/stage1_20261128/depth'; I3=G/'research/i3'; SRC=D/'builds/r4_depth_trace.c'; BUILD=D/'builds/wasm_trace'; OUT=D/'runs'; name='r4_depth_trace_screen3'; episodes=['s3v3va-ro-9300005','s3v3va-wa-9300305','s3v3va-fo-9300457']; pool=D/'pool_screen3'; pool.mkdir(exist_ok=True)
for ep in episodes:
 z=G/'out/keep'/f'{ep}.zip'; link=pool/z.name
 if not link.exists(): link.symlink_to(z)
flags=(I3/'builds/r4_clone_control/flags.txt').read_text().strip()+' DEPTH_TRACE=1'; work=BUILD/'src'; work.mkdir(parents=True,exist_ok=True); shutil.copy(SRC,work/'solution.c'); shutil.copy(ROOT/'research/single_model/linejac/CMakeLists.txt',work/'CMakeLists.txt')
tool='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'; native='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'; config=['cmake','-S',str(work),'-B',str(BUILD/'build'),f'-DCMAKE_TOOLCHAIN_FILE={tool}',f'-DVIOBENCH_NATIVE_DIR={native}',f'-DCMAKE_C_FLAGS={" ".join("-D"+x for x in flags.split())}']; env=__import__('os').environ.copy(); env['PATH']='/data/backups/rganapa/Sebastian/venv-teacher/bin:'+env.get('PATH','')
for cmd in (config,['cmake','--build',str(BUILD/'build')]):
 p=subprocess.run(cmd,capture_output=True,text=True,env=env)
 if p.returncode: raise RuntimeError(p.stdout[-2000:]+'\n'+p.stderr[-2000:])
wasm=BUILD/'solution.wasm'; shutil.copy(BUILD/'build/solution.wasm',wasm); (BUILD/'flags.txt').write_text(flags+'\n')
sys.path.insert(0,str(ROOT)); from research.single_model import run_variant as RV
anchor=G/'agents/anchors/builds/snace6e1/solution.wasm'; rows=[]
for ep in episodes:
 arch=Path(f'{ep}.zip'); trace=RV.run_guest_fast(wasm,pool,OUT,workers=1,name=name+'_'+ep); base=RV.run_guest_fast(anchor,pool,OUT,workers=1,name='anchor_'+ep); tr=json.loads(trace.read_text())['rows'][0]; ba=json.loads(base.read_text())['rows'][0]; log=next((trace.parent/arch.stem/'report/logs').glob('*/stderr.txt')); lines=[x for x in log.read_text(errors='replace').splitlines() if x.startswith('DTR ')]; tracefile=D/f'track_depth_trace_{ep}.txt'; tracefile.write_text('\n'.join(lines)+'\n'); rows.append({'episode':ep,'trace_ate':tr.get('ate_full'),'anchor_ate':ba.get('ate_full'),'identity':tr.get('ate_full')==ba.get('ate_full'),'obs_rows':len(lines),'trace_log':str(log),'trace_file':str(tracefile),'run':str(trace),'anchor_run':str(base)})
out={'wasm_sha256':hashlib.sha256(wasm.read_bytes()).hexdigest(),'flags':flags,'episodes':rows}; (D/'screen3_trace_status.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
