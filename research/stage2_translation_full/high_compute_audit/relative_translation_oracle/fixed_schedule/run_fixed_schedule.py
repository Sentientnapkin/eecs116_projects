#!/usr/bin/env python3
"""Matched fixed-clone schedule smoke: no-RT baseline, perfect RT, RT+tilt."""
import argparse, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
S=Path('/data/backups/rganapa/Sebastian'); G=S/'gen3'; PY=S/'venv-teacher/bin/python'
SOURCE=HERE/'source_fixed_schedule.c'
EXPECTED_SOURCE='4c749b46f64fd079cbe132c520b0758b66826b2ca82d7765ecc7e7e8aa5ce6f8'
BASE=G/'agents/anchors/builds/snace6e1/solution.wasm'
BASEFLAGS=(G/'agents/anchors/builds/snace6e1/flags.txt').read_text().strip()
OR_TAB=G/'research/i3/data/or_tab.bin'
TOOLCHAIN=Path('/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake')
NATIVE=Path('/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native')
ARCHIVES={'s3v3va-fo-9300457':'/data/backups/rganapa/Sebastian/gen3/out/keep/s3v3va-fo-9300457.zip',
          's3v3va-ro-9300005':'/data/backups/rganapa/Sebastian/gen3/out/keep/s3v3va-ro-9300005.zip',
          's3v3va-wa-9300305':'/data/backups/rganapa/Sebastian/gen3/out/keep/s3v3va-wa-9300305.zip'}

# Same backend flags for every arm. AN_ACE is removed because its state-adaptive
# cadence is the source of the prior warehouse pair-list mismatch.
COMMON=' '.join(x for x in BASEFLAGS.split() if not x.startswith(('AN_ACE=','AN_DTH=','AN_CEF=')))
COMMON += ' AN_ACE=0 CLONE_EVERY=10 MAX_CLONES=8'
ARMS={
 'fixed_no_rt': COMMON,
 'fixed_control': COMMON+' OR=1 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002 OR_RT_EXACT_AGE=1',
 'fixed_perfect_rt': COMMON+' OR=1 OR_RT_ON=1 OR_RT=0 OR_NK=0 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002 OR_RT_EXACT_AGE=1',
 'fixed_tilt_perfect_rt': COMMON+' OR=1 OR_RT_ON=1 OR_RT=0 OR_NK=0 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002 OR_RT_EXACT_AGE=1 OR_GRAV_ON=1 OR_GRAV=0.02 OR_GRAV_EV=10 OR_GRAV_T1=100000 OR_NK=0'}

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def atomic(p,x):
 p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');os.replace(t,p)
def build(name,flags):
 dest=HERE/'builds'/name; wasm=dest/'solution.wasm'; receipt=dest/'receipt.json'
 if wasm.exists() and receipt.exists():
  old=json.loads(receipt.read_text())
  if old.get('source_sha256')==sha(SOURCE) and old.get('flags')==flags and old.get('wasm_sha256')==sha(wasm):return old
 dest.mkdir(parents=True,exist_ok=True); src=dest/'src';src.mkdir(exist_ok=True)
 (src/'solution.c').write_bytes(SOURCE.read_bytes());(src/'CMakeLists.txt').write_bytes((HERE/'CMakeLists.template').read_bytes())
 env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CMAKE_BUILD_PARALLEL_LEVEL='1')
 cflags=' '.join('-D'+x for x in flags.split())
 cmds=[['cmake','-S',str(src),'-B',str(src/'build'),f'-DCMAKE_TOOLCHAIN_FILE={TOOLCHAIN}',f'-DVIOBENCH_NATIVE_DIR={NATIVE}',f'-DCMAKE_C_FLAGS={cflags}'],['cmake','--build',str(src/'build'),'--parallel','1']]
 for i,cmd in enumerate(cmds):
  with (dest/f'build_{i}.log').open('w') as log: subprocess.run(cmd,cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
 product=src/'build/solution.wasm'
 if not product.is_file():raise RuntimeError(f'{name}: no wasm')
 wasm.write_bytes(product.read_bytes()); r={'name':name,'flags':flags,'source_sha256':sha(SOURCE),'wasm_sha256':sha(wasm),'wasm_path':str(wasm)};atomic(receipt,r);return r

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--status',action='store_true');a=ap.parse_args();stp=HERE/'status.json'
 if a.status: print(stp.read_text() if stp.exists() else '{"status":"not_started"}');return
 if sha(SOURCE)!=EXPECTED_SOURCE:raise RuntimeError('source hash changed')
 if not OR_TAB.is_file():raise RuntimeError('OR ground truth lookup table missing')
 for ep,p in ARCHIVES.items():
  if not Path(p).is_file():raise RuntimeError(f'missing local archive {ep}')
 cp=subprocess.run([str(PY),str(ROOT/'research/stage1_20261128/storage/capacity_gate.py'),'check'],capture_output=True,text=True,timeout=30)
 if cp.returncode:raise RuntimeError('capacity gate failed: '+cp.stdout[-500:]+cp.stderr[-500:])
 sys.path.insert(0,str(ROOT));from research.single_model import run_variant as rv
 st=json.loads(stp.read_text()) if stp.exists() else {'arms':{}}
 st.update(status='running',scope='3 existing pilot flights; same fixed 10-frame clone schedule and 8-clone window; local CPU only; no training/GPU/server/TEST',
   capacity_gate=cp.stdout.strip(),baseline_anchor_sha256=sha(BASE),source_sha256=sha(SOURCE),arms=st.get('arms',{}),clone_policy={'AN_ACE':0,'CLONE_EVERY':10,'MAX_CLONES':8,'reference_frame':'exact k-10; event every k=10,20,...'})
 atomic(stp,st)
 pool=HERE/'pool';pool.mkdir(exist_ok=True)
 for p in pool.iterdir():
  if p.is_symlink() or p.is_file():p.unlink()
 for ep,p in ARCHIVES.items():(pool/(ep+'.zip')).symlink_to(Path(p).resolve())
 built={}
 for n,f in ARMS.items():
  built[n]=build(n,f);st.setdefault('builds',{})[n]=built[n];atomic(stp,st)
 os.environ.update(VIOBENCH_PNG_CACHE='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 for n in ARMS:
  if st['arms'].get(n,{}).get('status')=='complete':continue
  score=rv.run_guest_fast(Path(built[n]['wasm_path']),pool,HERE/'runs',workers=1,name='fixed_schedule_'+n)
  data=json.loads(score.read_text()); rows=data['rows']
  if len(rows)!=3 or any(not r.get('completed') or r.get('failure') or r.get('ate_full') is None or r.get('filled_full',0) for r in rows):raise RuntimeError(f'{n} score incomplete/failed')
  ate={r['episode']:float(r['ate_full']) for r in rows}
  if set(ate)!=set(ARCHIVES):raise RuntimeError(f'{n} wrong episode set')
  diag={}
  for ep in ARCHIVES:
   logs=list((score.parent/ep/'report/logs').glob('*/stderr.txt'))
   if len(logs)!=1:raise RuntimeError(f'{n}/{ep}: expected one stderr')
   t=logs[0].read_text(errors='replace')
   if 'ORX nomatch' in t:raise RuntimeError(f'{n}/{ep}: lookup mismatch')
   if n in ('fixed_no_rt','fixed_control'):
    diag[ep]={'event_pairs':[],'rt_hook_disabled':True}
   else:
    events=[tuple(map(int,x)) for x in re.findall(r'^RT_EVENT (\d+) (\d+)$',t,re.M)]
    skips=[tuple(map(int,x)) for x in re.findall(r'^RT_SKIP (\d+) (\d+)$',t,re.M)]
    diag[ep]={'event_pairs':events,'skipped_pairs':skips,'event_pair_sha256':hashlib.sha256(json.dumps(events,separators=(',',':')).encode()).hexdigest(),'attempted':len(events),'skipped':len(skips)}
    expected=[(k,k-10) for k in range(10,1200,10)]
    if events!=expected or skips:raise RuntimeError(f'{n}/{ep}: fixed schedule incomplete or unstable {len(events)} events, skips={len(skips)}')
  st['arms'][n]={'status':'complete','score_path':str(score),'wasm_sha256':built[n]['wasm_sha256'],'ate_by_episode_m':ate,'diagnostics':diag,'workers':1,'score_row_fuel_fields':{r['episode']:{k:v for k,v in r.items() if 'fuel' in k.lower()} for r in rows}}
  atomic(stp,st)
 # No-op instrumentation must be bit/score-identical to the same-policy baseline.
 a0=st['arms']['fixed_no_rt']['ate_by_episode_m'];ac=st['arms']['fixed_control']['ate_by_episode_m']
 if a0!=ac:raise RuntimeError(f'no-GT control failed baseline identity: {a0} != {ac}')
 pairlists=[st['arms'][n]['diagnostics'] for n in ('fixed_perfect_rt','fixed_tilt_perfect_rt')]
 match=all(pairlists[0][ep]['event_pairs']==pairlists[1][ep]['event_pairs'] for ep in ARCHIVES)
 st.update(status='complete',finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),no_gt_control_identity='passed exact per-flight ATE',shared_rt_pair_gate='passed' if match else 'failed',same_applied_pair_ids=match)
 atomic(stp,st)
 print(json.dumps({'status':st['status'],'same_applied_pair_ids':match,'ate':{n:st['arms'][n]['ate_by_episode_m'] for n in ARMS},'status_path':str(stp)},indent=2))
if __name__=='__main__':main()
