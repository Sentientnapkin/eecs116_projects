#!/usr/bin/env python3
"""Resumable three-flight corrected-depth noise diagnostic (CPU evaluator only).

Arms hold the corrected depth24 maps and estimator covariance fixed.  They inject
either no measurement perturbation, independent 10% per accepted landmark query,
or an episode-persistent +/-10% multiplicative scale error.  This is diagnostic
only: it does not select or promote any build.
"""
import hashlib, importlib.util, json, os, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np

ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
GEN=Path('/data/backups/rganapa/Sebastian/gen3')
ST=ROOT/'research/stage1_20261128'; DEPTH=ST/'depth'; OLD=ST/'depth_validation'
OUT=ST/'depth_noise_diag'; OUT.mkdir(parents=True,exist_ok=True)
PY='/data/backups/rganapa/Sebastian/venv-teacher/bin/python'
TOOL='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'
NAT='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'
CM=ROOT/'research/single_model/linejac/CMakeLists.txt'
SHM=Path('/dev/shm/stage1_depth_noise_diag_f16.bin')
EPISODES=['s3v3va-ro-9300005','s3v3va-wa-9300305','s3v3va-fo-9300457']
ARMS=['perfect_control','landmark_iid10','shared_scale_plus10','shared_scale_minus10']
STATUS=OUT/'status.json'
BASE1=(GEN/'research/i3/builds/r4_clone_control/flags.txt').read_text().strip()
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
sys.path.insert(0,str(ROOT))
from research.single_model import run_variant as RV
sys.path.insert(0,str(OLD))
spec=importlib.util.spec_from_file_location('depth24_screen',OLD/'run_24_screen.py')
screen=importlib.util.module_from_spec(spec); spec.loader.exec_module(screen)

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def atomic(o):
 t=STATUS.with_suffix('.json.tmp');t.write_text(json.dumps(o,indent=2,sort_keys=True)+'\n');t.replace(STATUS)
def runrow(scores,ep):
 d=json.loads(Path(scores).read_text()); rows=[r for r in d.get('rows',[]) if r.get('episode')==ep]
 if len(rows)!=1: raise RuntimeError(f'{ep}: expected exactly one score row, got {len(rows)}')
 r=rows[0]
 if not r.get('completed') or r.get('error') or r.get('failure') or r.get('ate_full') is None or r.get('filled_full',0):
  raise RuntimeError(f'{ep}: incomplete/invalid evaluator row: {r}')
 logs=list((Path(scores).parent/ep/'report/logs').glob('*/stderr.txt'))
 txt=logs[0].read_text(errors='replace') if logs else ''
 m=re.search(r'DROW\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)',txt)
 nis=[float(x) for x in re.findall(r'^DNIS\s+([0-9.eE+-]+)',txt,re.M)]
 return {'scores':str(scores),'ate_full_m':float(r['ate_full']),'filled_full':int(r.get('filled_full',0)),
         'drow':list(map(int,m.groups())) if m else None,'nis_n':len(nis),
         'nis_median':float(np.median(nis)) if nis else None,'nis_p95':float(np.quantile(nis,.95)) if nis else None,
         'stderr':str(logs[0]) if logs else None}

def perturbed_source(arm):
 s=screen.patch_source()
 marker='''    *z=(1-a)*(1-b)*q[0]+a*(1-b)*q[1]+(1-a)*b*q[2]+a*b*q[3];return *z>0.05;'''
 if marker not in s: raise RuntimeError('corrected depth lookup source anchor changed')
 if arm=='perfect_control': addition='''    *z=(1-a)*(1-b)*q[0]+a*(1-b)*q[1]+(1-a)*b*q[2]+a*b*q[3];return *z>0.05;'''
 elif arm=='landmark_iid10':
  addition='''    *z=(1-a)*(1-b)*q[0]+a*(1-b)*q[1]+(1-a)*b*q[2]+a*b*q[3];
    /* Deterministic independent Gaussian per accepted landmark query. */
    static uint32_t rng=0x71a2c39du; rng^=rng<<13; rng^=rng>>17; rng^=rng<<5;
    double u1=((rng&0x00ffffffu)+1.0)/16777217.0; rng^=rng<<13; rng^=rng>>17; rng^=rng<<5;
    double u2=((rng&0x00ffffffu)+1.0)/16777217.0;
    *z *= (1.0 + 0.10*sqrt(-2.0*log(u1))*cos(6.283185307179586*u2)); return *z>0.05;'''
 elif arm=='shared_scale_plus10': addition='''    *z=(1-a)*(1-b)*q[0]+a*(1-b)*q[1]+(1-a)*b*q[2]+a*b*q[3]; *z*=1.10; return *z>0.05;'''
 elif arm=='shared_scale_minus10': addition='''    *z=(1-a)*(1-b)*q[0]+a*(1-b)*q[1]+(1-a)*b*q[2]+a*b*q[3]; *z*=0.90; return *z>0.05;'''
 else: raise ValueError(arm)
 s=s.replace(marker,addition)
 return s

def build(ep,arm):
 b=OUT/'builds'/ep/arm; srcdir=b/'src';srcdir.mkdir(parents=True,exist_ok=True)
 (srcdir/'solution.c').write_text(perturbed_source(arm))
 cm=CM.read_text().replace('project(gp_msckf_c1_exact C)','project(gp_msckf_c1_exact C ASM)')
 cm+='\nset_source_files_properties(depth_blob.S PROPERTIES COMPILE_FLAGS "--target=wasm32-wasi")\ntarget_sources(solution PRIVATE depth_blob.S)\ntarget_link_options(solution PRIVATE "-Wl,--initial-memory=268435456" "-Wl,--max-memory=2147483648")\n'
 (srcdir/'CMakeLists.txt').write_text(cm)
 (srcdir/'depth_blob.S').write_text('.section .rodata.stage1_depth,"",@\n.global stage1_depth_blob\nstage1_depth_blob:\n.incbin "'+str(SHM)+'"\n.size stage1_depth_blob, .-stage1_depth_blob\n')
 flags=BASE1+' DEPTH_ORACLE_ON=1 DEPTH_USE=1 DEPTH_TRACE=0 DEPTH_SIGMA_FRAC=0.10 DEPTH_SIGMA_MIN=0.005 DENSE_DEPTH_TRANSPORT=1'
 (b/'flags.txt').write_text(flags+'\n')
 cfg=['cmake','-S',str(srcdir),'-B',str(b/'build'),f'-DCMAKE_TOOLCHAIN_FILE={TOOL}',f'-DVIOBENCH_NATIVE_DIR={NAT}',f'-DCMAKE_C_FLAGS={" ".join("-D"+x for x in flags.split())}']
 for cmd in (cfg,['cmake','--build',str(b/'build')]):
  p=subprocess.run(cmd,capture_output=True,text=True)
  if p.returncode: raise RuntimeError(f'{ep}/{arm} build failed: {p.stdout[-1500:]} {p.stderr[-1500:]}')
 wasm=b/'solution.wasm'; shutil.copy(b/'build/solution.wasm',wasm)
 return wasm,sha(wasm),flags

def cleanup(wasm):
 p=Path(wasm);shutil.rmtree(p.parent/'build',ignore_errors=True);p.unlink(missing_ok=True)

def main():
 state={'status':'running','started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'scope':'3 existing validation episodes, one per class; 4 matched arms; no downloads or submission evaluator',
        'episodes':EPISODES,'arms':ARMS,'sigma_frac_covariance_all_arms':0.10,
        'injection':'iid Gaussian per accepted landmark query OR one episode-persistent multiplicative +/-10% scale',
        'seed':'fixed xorshift32 seed 0x71a2c39d; each episode Wasm process restarts same sequence',
        'max_active_map_bytes':184320000,'depth_assets_dir':str(DEPTH/'out'),'results':{}}
 if STATUS.exists():
  previous=json.loads(STATUS.read_text())
  if previous.get('scope')!=state['scope'] or previous.get('episodes')!=EPISODES: raise RuntimeError('status/config mismatch')
  state.update(previous);state['status']='running'
 atomic(state)
 for ep in EPISODES:
  state['current_episode']=ep;state['results'].setdefault(ep,{})
  for arm in ARMS:
   if state['results'][ep].get(arm,{}).get('status')=='complete': continue
   ref=DEPTH/'out'/(ep+'_depth320.npz')
   if not ref.is_file(): raise FileNotFoundError(f'corrected depth24 asset missing: {ref}')
   with np.load(ref,allow_pickle=False) as z:
    if z['depth'].shape!=(1200,240,320) or z['depth'].dtype!=np.float16: raise RuntimeError(f'{ep}: unexpected corrected depth tensor')
    z['depth'].tofile(SHM)
   if SHM.stat().st_size!=184320000: raise RuntimeError(f'{ep}: depth map byte count mismatch')
   wasm=None
   try:
    wasm,wsha,flags=build(ep,arm)
    pool=OUT/'pools'/ep;pool.mkdir(parents=True,exist_ok=True)
    ziplink=pool/(ep+'.zip');ziplink.unlink(missing_ok=True)
    source=Path('/data/backups/rganapa/Sebastian/gen3/out/keep')/(ep+'.zip')
    if not source.is_file(): raise FileNotFoundError(f'local evaluator ZIP absent (downloads prohibited): {source}')
    ziplink.symlink_to(source)
    name=f'depthdiag_{arm}_{ep}'
    score=RV.run_guest_fast(wasm,pool,OUT/'runs',workers=1,name=name)
    row=runrow(score,ep)
    if arm=='perfect_control':
     old=json.loads((OLD/'status.json').read_text())['episodes'][ep]['active']['ate_full']
     delta=abs(row['ate_full_m']-float(old))
     if delta>1e-9: raise RuntimeError(f'{ep}: no-noise arm failed matched corrected-depth24 baseline: new={row["ate_full_m"]:.15g}, old={old:.15g}, abs_delta={delta:.3g}')
     row['matched_corrected_depth24_ate_m']=float(old);row['matched_baseline_abs_delta_m']=delta
    state['results'][ep][arm]={'status':'complete','wasm_sha256':wsha,'flags':flags,'injected_measurements':arm!='perfect_control',**row}
    atomic(state)
   finally:
    SHM.unlink(missing_ok=True)
    if wasm: cleanup(wasm)
  atomic(state)
 state['status']='complete';state['current_episode']=None;state['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(state)

if __name__=='__main__': main()
