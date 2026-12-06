#!/usr/bin/env python3
"""Resumable direct guest-pixel dense-depth oracle screen (one label per module)."""
import os,json,shutil,subprocess,hashlib,re,sys,time,zipfile
from pathlib import Path
import numpy as np
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); GEN=Path('/data/backups/rganapa/Sebastian/gen3')
ST=ROOT/'research/stage1_20261128'; D=ST/'depth'; OUT=ST/'depth_validation'; AUD=ST/'depth_fusion_audit'
TOOL='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'; NAT='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'; CLANG='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/bin/clang'; CM=ROOT/'research/single_model/linejac/CMakeLists.txt'
I3=GEN/'research/i3'; BASE0=(I3/'builds/r4_clone_or0_gate/flags.txt').read_text().strip(); BASE1=(I3/'builds/r4_clone_control/flags.txt').read_text().strip(); SRC=(D/'builds/r4_depth_oracle.c').read_text()
EPISODES=['s3v3va-ro-9300005','s3v3va-ro-9300009','s3v3va-ro-9300014','s3v3va-ro-9300016','s3v3va-ro-9300017','s3v3va-ro-9300021','s3v3va-ro-9300024','s3v3va-ro-9300030','s3v3va-wa-9300300','s3v3va-wa-9300305','s3v3va-wa-9300306','s3v3va-wa-9300313','s3v3va-wa-9300314','s3v3va-wa-9300316','s3v3va-wa-9300318','s3v3va-wa-9300321','s3v3va-fo-9300452','s3v3va-fo-9300457','s3v3va-fo-9300460','s3v3va-fo-9300463','s3v3va-fo-9300467','s3v3va-fo-9300472','s3v3va-fo-9300474','s3v3va-fo-9300477']
SHM=Path('/dev/shm/stage1_depth_validation_float16.bin'); env=os.environ.copy(); env['PATH']='/data/backups/rganapa/Sebastian/venv-teacher/bin:'+env.get('PATH',''); sys.path.insert(0,str(ROOT)); from research.single_model import run_variant as RV
STATUS=OUT/'status.json'
def atomic(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2)+'\n'); tmp.replace(path)
def patch_source():
 s=SRC
 old='''    if (frame < 0 || frame >= 1200) return 0;
    double u = (u640 + 0.5) * 0.5 - 0.5, v = (v480 + 0.5) * 0.5 - 0.5;
    int x = (int)lrint(u), y = (int)lrint(v);
    if (x < 0 || x >= 320 || y < 0 || y >= 240) return 0;
    unsigned int key = ((unsigned int)frame * 240u + (unsigned int)y) * 320u + (unsigned int)x;
    size_t lo = 0, hi = STAGE1_DEPTH_ENTRY_COUNT;
    while (lo < hi) { size_t mid = lo + (hi - lo) / 2; if (stage1_depth_entries[mid].key < key) lo = mid + 1; else hi = mid; }
    if (lo == STAGE1_DEPTH_ENTRY_COUNT || stage1_depth_entries[lo].key != key) return 0;
    *z = stage1_depth_entries[lo].zmm * 0.001;
    return *z > 0.05;'''
 new='''    if (frame < 0 || frame >= 1200 || !isfinite(u640) || !isfinite(v480)) return 0;
    double u=u640, v=v480; /* source pixels are already guest-native 320x240 */
    if (u < 0 || v < 0 || u >= 319 || v >= 239) return 0;
    int x=(int)floor(u), y=(int)floor(v); double a=u-x,b=v-y;
    size_t base=((size_t)frame*240u+(size_t)y)*320u+(size_t)x; float q[4];
    for(int i=0;i<4;i++){ unsigned int k=(i>=2?320u:0u)+(i&1); unsigned int h=(unsigned int)stage1_depth_blob[2*(base+k)]|((unsigned int)stage1_depth_blob[2*(base+k)+1]<<8); unsigned int sign=(h&0x8000u)<<16,e=(h>>10)&31u,m=h&1023u,bits;
      if(e==0){if(!m)bits=sign;else{int sh=0;while((m&1024u)==0){m<<=1;sh++;}m&=1023u;bits=sign|((unsigned int)(113-sh)<<23)|(m<<13);}}
      else if(e==31)bits=sign|0x7f800000u|(m<<13);else bits=sign|((e+112u)<<23)|(m<<13);
      memcpy(&q[i],&bits,4); if(!isfinite(q[i])||q[i]<=0)return 0;
    }
    double hi=fmax(fmax(q[0],q[1]),fmax(q[2],q[3])), sorted[4]={q[0],q[1],q[2],q[3]};
    for(int i=0;i<4;i++)for(int j=i+1;j<4;j++)if(sorted[j]<sorted[i]){double t=sorted[i];sorted[i]=sorted[j];sorted[j]=t;}
    double med=(sorted[1]+sorted[2])*0.5, lo=fmin(fmin(q[0],q[1]),fmin(q[2],q[3]));
    if(hi-lo>fmax(0.03,0.01*med))return 0;
    *z=(1-a)*(1-b)*q[0]+a*(1-b)*q[1]+(1-a)*b*q[2]+a*b*q[3];return *z>0.05;'''
 if old not in s: raise RuntimeError('corrected lookup anchor not found')
 s=s.replace(old,new).replace('#include "depth_table.h"','#include <stdint.h>\nextern const unsigned char stage1_depth_blob[];')
 needle='''    if (m2 > gq) {
#if OR && DEPTH_ORACLE_ON && DEPTH_USE'''; repl='''#if OR && DEPTH_ORACLE_ON && DEPTH_USE
    if (depth_added) fprintf(stderr, \"DNIS %.9g\\n\", m2 / gq);
#endif
    if (m2 > gq) {
#if OR && DEPTH_ORACLE_ON && DEPTH_USE''';
 if needle not in s: raise RuntimeError('NIS insertion anchor missing')
 s=s.replace(needle,repl,1)
 return s
def build(name,base,active=False):
 b=OUT/'builds'/name; w=b/'src'; w.mkdir(parents=True,exist_ok=True); (w/'solution.c').write_text(patch_source()); cm=CM.read_text()
 if active:
  cm=cm.replace('project(gp_msckf_c1_exact C)','project(gp_msckf_c1_exact C ASM)')+'\nset_source_files_properties(depth_blob.S PROPERTIES COMPILE_FLAGS "--target=wasm32-wasi")\ntarget_sources(solution PRIVATE depth_blob.S)\ntarget_link_options(solution PRIVATE "-Wl,--initial-memory=268435456" "-Wl,--max-memory=2147483648")\n'; (w/'depth_blob.S').write_text('.section .rodata.stage1_depth,"",@\n.global stage1_depth_blob\nstage1_depth_blob:\n.incbin "'+str(SHM)+'"\n.size stage1_depth_blob, .-stage1_depth_blob\n')
 (w/'CMakeLists.txt').write_text(cm); flags=base+' DEPTH_ORACLE_ON=1 DEPTH_USE='+('1' if active else '0')+' DEPTH_TRACE=0 DEPTH_SIGMA_FRAC=0.10 DEPTH_SIGMA_MIN=0.005'+(' DENSE_DEPTH_TRANSPORT=1' if active else ''); (b/'flags.txt').write_text(flags+'\n')
 cfg=['cmake','-S',str(w),'-B',str(b/'build'),f'-DCMAKE_TOOLCHAIN_FILE={TOOL}',f'-DVIOBENCH_NATIVE_DIR={NAT}',f'-DCMAKE_C_FLAGS={" ".join("-D"+x for x in flags.split())}']
 for cmd in (cfg,['cmake','--build',str(b/'build')]):
  p=subprocess.run(cmd,capture_output=True,text=True,env=env)
  if p.returncode: raise RuntimeError(name+' build failed '+p.stdout[-2000:]+' '+p.stderr[-2000:])
 wasm=b/'solution.wasm'; shutil.copy(b/'build/solution.wasm',wasm); return wasm,hashlib.sha256(wasm.read_bytes()).hexdigest(),flags
def cleanup_module(wasm):
 p=Path(wasm); shutil.rmtree(p.parent/'build',ignore_errors=True); p.unlink(missing_ok=True)
def eval_one(name,wasm,ep):
 pool=OUT/'pools'/ep; pool.mkdir(parents=True,exist_ok=True); link=pool/(ep+'.zip'); link.unlink(missing_ok=True); link.symlink_to(GEN/'out/keep'/(ep+'.zip'))
 scores=RV.run_guest_fast(wasm,pool,OUT/'runs',workers=1,name=name); dat=json.loads(scores.read_text()); row=next(x for x in dat['rows'] if x.get('episode')==ep)
 if not row.get('completed') or row.get('error') or row.get('failure') or row.get('ate_full') is None or row.get('filled_full',0): raise RuntimeError(f'incomplete/failed evaluation: {ep}: {row}')
 logs=list((scores.parent/ep/'report/logs').glob('*/stderr.txt')); log=logs[0] if logs else None; txt=log.read_text(errors='replace') if log else ''; m=re.search(r'DROW\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)',txt)
 nis=[float(v) for v in re.findall(r'^DNIS\s+([0-9.eE+-]+)',txt,re.M)]
 return {'scores':str(scores),'ate_full':row.get('ate_full'),'filled_full':row.get('filled_full'),'drow':list(map(int,m.groups())) if m else None,'innovation_gate_ratio_count':len(nis),'innovation_gate_ratio_mean':float(np.mean(nis)) if nis else None,'innovation_gate_ratio_median':float(np.median(nis)) if nis else None,'innovation_gate_ratio_worst':float(np.max(nis)) if nis else None,'stderr':str(log) if log else None}
def check_reference(ep):
 p=D/'out'/(ep+'_depth320.npz')
 with np.load(p) as z:
  depth=z['depth']; valid=z['valid']; K=z['K']; assert depth.shape==(1200,240,320) and np.array_equal(np.isfinite(depth),valid)
  # Runtime input stores native 640x480 intrinsics; guest_config(320,240) center-scales to these renderer K values.
  with zipfile.ZipFile(GEN/'out/keep'/(ep+'.zip')) as arc:
   import yaml
   sensor=yaml.safe_load(arc.read(ep+'/mav0/cam0/sensor.yaml'))
  intr=sensor.get('intrinsics', sensor.get('camera_intrinsics'))
  # Explicit formula from the episode guest_config scaling; NPZ K is the renderer's 320x240 K.
  raw=np.asarray(intr,dtype=float).reshape(-1); fx,fy,cx,cy=raw[:4]
  guest=np.array([fx*.5,fy*.5,(cx+0.5)*.5-.5,(cy+0.5)*.5-.5]); label=np.array([K[0,0],K[1,1],K[0,2],K[1,2]])
  if not np.allclose(guest,label,atol=1e-5): raise RuntimeError(f'{ep} guest K mismatch {guest} vs {label}; sensor={sensor}')
  # Independent Python version of the exact C query, including invalid rejection and middle-two median.
  rng=np.random.default_rng(1162026); pts=np.column_stack([rng.integers(0,1200,10000),rng.uniform(0,318.999,10000),rng.uniform(0,238.999,10000)])
  def query(fr,u,v):
   x=int(np.floor(u)); y=int(np.floor(v)); a=u-x;b=v-y; q=depth[fr,y:y+2,x:x+2].astype(np.float32).ravel()
   if not np.isfinite(q).all() or (q<=0).any():return None
   med=float((np.sort(q)[1]+np.sort(q)[2])*0.5)
   if float(q.max()-q.min())>max(.03,.01*med):return None
   return float((1-a)*(1-b)*q[0]+a*(1-b)*q[1]+(1-a)*b*q[2]+a*b*q[3])
  accepted=0
  for fr,u,v in pts: accepted+=query(int(fr),float(u),float(v)) is not None
  # Include deterministic edge samples around invalid forest masks and class-specific coverage context.
  return {'npz':str(p),'shape':list(depth.shape),'dtype':str(depth.dtype),'valid_fraction':float(valid.mean()),'K_renderer_guest320':label.tolist(),'K_from_sensor_guest_config':guest.tolist(),'intrinsics_match':True,'python_reference_seeded_queries':10000,'python_reference_hits':accepted,'full_float16_payload_bytes':int(depth.nbytes),'invalid_pixel_fraction':float(1-valid.mean())}
def main():
 gate=subprocess.run([sys.executable,str(ST/'storage/capacity_gate.py'),'check'],capture_output=True,text=True)
 if gate.returncode: raise RuntimeError('capacity gate failed '+gate.stdout+gate.stderr)
 status={'status':'running','screen':'24 episodes, 8 per class','started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'capacity_gate':gate.stdout.strip(),'assumed_sigma_frac':0.10,'noise_injection':False,'episodes':{},'parity':{},'source':str(D/'builds/r4_depth_oracle.c')}; atomic(STATUS,status)
 w0,h0,_=build('or0_compileout',BASE0); h0_expected='1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'
 if h0!=h0_expected: raise RuntimeError('OR0 parity hash failure '+h0)
 w1,h1,_=build('or1_off',BASE1)
 if h1!='f8131669518475085cb72bf185b83a405810eed66e244950f6fd56f0773f9aa0': raise RuntimeError('OR1 OFF parity hash failure '+h1)
 status['parity']={'or0_hash':h0,'or0_expected':h0_expected,'or0_identical':h0==h0_expected,'or1_off_hash':h1,'or1_off_expected':'f8131669518475085cb72bf185b83a405810eed66e244950f6fd56f0773f9aa0','or1_off_identical':True}; atomic(STATUS,status)
 for ep in EPISODES:
  if ep in status['episodes'] and status['episodes'][ep].get('status')=='complete': continue
  status['current_episode']=ep; atomic(STATUS,status)
  ref=check_reference(ep); npz=D/'out'/(ep+'_depth320.npz')
  with np.load(npz) as zz: zz['depth'].tofile(SHM)
  if SHM.stat().st_size!=184320000: raise RuntimeError('unexpected full raw float16 bytes')
  try:
   off=eval_one('corrected_off_'+ep,w1,ep)
   active,sha,flags=build('corrected_finite10_'+ep,BASE1,True)
   try: on=eval_one('corrected_finite10_'+ep,active,ep)
   finally: cleanup_module(active)
  finally: SHM.unlink(missing_ok=True)
  anchor_path=(D/'runs/anchor-1a169f28/scores.json' if ep=='s3v3va-wa-9300300' else D/'runs'/('anchor_'+ep+'-1a169f28')/'scores.json')
  anchor_ate=None
  if anchor_path.exists():
   anchor=json.loads(anchor_path.read_text()); ar=next((x for x in anchor['rows'] if x.get('episode')==ep),None); anchor_ate=ar.get('ate_full') if ar else None
  same=(off['ate_full']==anchor_ate) if anchor_ate is not None else None
  if same is False: raise RuntimeError(f'{ep}: depth-off ATE differs from matching anchor {off["ate_full"]} != {anchor_ate}')
  status['episodes'][ep]={'status':'complete','class':ep.split('-')[1],'reference':ref,'active_sha256':sha,'flags':flags,'off':off,'active':on,'control_ate':off['ate_full'],'anchor_ate':anchor_ate,'off_ate_identical_to_anchor':same,'delta_active_vs_control':on['ate_full']-off['ate_full'] if on['ate_full'] is not None else None,'delta_active_vs_anchor':on['ate_full']-anchor_ate if anchor_ate is not None and on['ate_full'] is not None else None}; atomic(STATUS,status)
 status['status']='complete'; status['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()); atomic(STATUS,status)
if __name__=='__main__': main()
