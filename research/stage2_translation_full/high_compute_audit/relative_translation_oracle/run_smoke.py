#!/usr/bin/env python3
"""Build and run a resumable local 3-flight exact-frame relative-T oracle smoke."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
S=Path('/data/backups/rganapa/Sebastian'); G=S/'gen3'; PY=S/'venv-teacher/bin/python'
BASE=G/'agents/anchors/builds/snace6e1/solution.wasm'
BASEFLAGS=(G/'agents/anchors/builds/snace6e1/flags.txt').read_text().strip()
BASE_C=HERE/'source_reusable_original.c'
EXPECTED_SOURCE='8e946e63bf7c9e008bf3e3e68d43978bbada3041c24c3f02d067074e43df8537'
EXPECTED_BASE='1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'
OR_TAB=G/'research/i3/data/or_tab.bin'
CMAKE=HERE/'CMakeLists.template'
TOOLCHAIN=Path('/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake')
NATIVE=Path('/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native')
ARCHIVES={'s3v3va-fo-9300457':'/data/backups/rganapa/Sebastian/gen3/out/keep/s3v3va-fo-9300457.zip',
          's3v3va-ro-9300005':'/data/backups/rganapa/Sebastian/gen3/out/keep/s3v3va-ro-9300005.zip',
          's3v3va-wa-9300305':'/data/backups/rganapa/Sebastian/gen3/out/keep/s3v3va-wa-9300305.zip'}
ARMS={
 'anchor': BASEFLAGS,
 'control': BASEFLAGS+' OR=1 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002 OR_RT_EXACT_AGE=1',
 'perfect_rt': BASEFLAGS+' OR=1 OR_RT_ON=1 OR_RT=0 OR_NK=0 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002 OR_RT_EXACT_AGE=1',
 'tilt_perfect_rt': BASEFLAGS+' OR=1 OR_RT_ON=1 OR_RT=0 OR_NK=0 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002 OR_RT_EXACT_AGE=1 OR_GRAV_ON=1 OR_GRAV=0.02 OR_GRAV_EV=10 OR_GRAV_T1=100000 OR_NK=0'}

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n');os.replace(tmp,path)
def patch_source():
 text=BASE_C.read_text(); original=hashlib.sha256(text.encode()).hexdigest()
 if original!=EXPECTED_SOURCE: raise RuntimeError(f'reusable source hash mismatch: {original}')
 if not OR_TAB.is_file():raise RuntimeError('existing OR_TAB GT lookup table is missing')
 macro='#ifndef OR_RT_EXACT_AGE\n#define OR_RT_EXACT_AGE 0\n#endif\n'
 marker='#ifndef OR_RT\n#define OR_RT 0\n#endif\n'
 if text.count(marker)!=1:raise RuntimeError('expected relative-translation macro insertion marker not unique')
 text=text.replace(marker,marker+macro,1)
 old='''        int c = or_clone_age(OR_RT_SPAN);
        if(c>=0 && (or_cfr[clones[c].id & 1023]<0 || or_k-or_cfr[clones[c].id & 1023]<=0)) { s1_rt_bad++; c=-1; }'''
 new='''#if OR_RT_EXACT_AGE
        int c=-1; int target_frame=or_k-OR_RT_SPAN;
        for(int ci=0;ci<nclones;ci++) if(or_cfr[clones[ci].id & 1023]==target_frame) { if(c>=0) { s1_rt_bad++; c=-1; break; } c=ci; }
        if(c<0) { s1_rt_exact_miss++; fprintf(stderr,\"RT_SKIP %d %d\\n\",or_k,target_frame); }
#else
        int c = or_clone_age(OR_RT_SPAN);
#endif
        if(c>=0 && (or_cfr[clones[c].id & 1023]<0 || or_k-or_cfr[clones[c].id & 1023]<=0)) { s1_rt_bad++; c=-1; }'''
 if text.count(old)!=1:raise RuntimeError('expected OR_RT clone selector not unique')
 text=text.replace(old,new,1)
 event_old='int kc = or_cfr[clones[c].id & 1023]; double Rc[9], pc[3], d[3], z[3], h[3], sk[9], tmp[3];'
 if text.count(event_old)!=1:raise RuntimeError('expected RT event endpoint marker not unique')
 text=text.replace(event_old,'int kc = or_cfr[clones[c].id & 1023]; fprintf(stderr,\"RT_EVENT %d %d\\n\",or_k,kc); double Rc[9], pc[3], d[3], z[3], h[3], sk[9], tmp[3];',1)
 marker='static int or_k = -1, or_i = -1, or_cfr[1024];'
 if text.count(marker)!=1:raise RuntimeError('expected OR_RT diagnostic counter marker not unique')
 text=text.replace(marker,marker+' static long s1_rt_exact_miss;',1)
 init='s1_rt_try=s1_rt_ok=s1_rt_bad=0; memset(s1_rt_age,0,sizeof s1_rt_age);'
 if text.count(init)!=1:raise RuntimeError('expected RT init marker not unique')
 text=text.replace(init,init+' s1_rt_exact_miss=0;',1)
 fin='fprintf(stderr,"\\nS1RT %ld %ld %ld",s1_rt_try,s1_rt_ok,s1_rt_bad);'
 if text.count(fin)!=1:raise RuntimeError('expected RT final diagnostic marker not unique')
 text=text.replace(fin,'fprintf(stderr,"\\nS1RTEXACT %ld\\n",s1_rt_exact_miss); '+fin,1)
 return text,original

def build(name,source,flags,st):
 dest=HERE/'builds'/name
 wasm=dest/'solution.wasm'; receipt=dest/'receipt.json'
 if wasm.exists() and receipt.exists():
  old=json.loads(receipt.read_text())
  if old.get('source_sha256')==sha(source) and old.get('flags')==flags and old.get('wasm_sha256')==sha(wasm):return old
 dest.mkdir(parents=True,exist_ok=True);srcdir=dest/'src';srcdir.mkdir(exist_ok=True)
 shutil.copy2(source,srcdir/'solution.c');shutil.copy2(CMAKE,srcdir/'CMakeLists.txt')
 env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CMAKE_BUILD_PARALLEL_LEVEL='1')
 cflags=' '.join('-D'+x for x in flags.split())
 commands=[['cmake','-S',str(srcdir),'-B',str(srcdir/'build'),f'-DCMAKE_TOOLCHAIN_FILE={TOOLCHAIN}',f'-DVIOBENCH_NATIVE_DIR={NATIVE}',f'-DCMAKE_C_FLAGS={cflags}'],
           ['cmake','--build',str(srcdir/'build'),'--parallel','1']]
 for idx,cmd in enumerate(commands):
  with (dest/f'build_{idx}.log').open('w') as log:subprocess.run(cmd,env=env,cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
 product=srcdir/'build/solution.wasm'
 if not product.is_file():raise RuntimeError(f'{name}: no output WASM')
 shutil.copy2(product,wasm)
 rec={'name':name,'flags':flags,'source_sha256':sha(source),'wasm_sha256':sha(wasm),'wasm_path':str(wasm)}
 atomic(receipt,rec);return rec

def run():
 import numpy as np
 os.environ.update(VIOBENCH_PNG_CACHE='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 sys.path.insert(0,str(ROOT));from research.single_model import run_variant as rv
 gate=json.loads((HERE/'geometry_check.json').read_text())
 if gate['status']!='pass':raise RuntimeError('synthetic geometry gate not passed')
 if sha(BASE)!=EXPECTED_BASE or sha(BASE_C)!=EXPECTED_SOURCE:raise RuntimeError('frozen anchor or reusable source hash mismatch')
 for ep,p in ARCHIVES.items():
  if not Path(p).is_file():raise RuntimeError(f'missing existing local pilot archive {ep}')
 # Read-only capacity check; artifacts/data footprint is small and existing archives are symlinked.
 cp=subprocess.run([str(PY),str(ROOT/'research/stage1_20261128/storage/capacity_gate.py'),'check'],capture_output=True,text=True,timeout=30)
 if cp.returncode:raise RuntimeError('local capacity gate check failed: '+cp.stdout[-1000:]+cp.stderr[-1000:])
 st_path=HERE/'status.json';st=json.loads(st_path.read_text()) if st_path.exists() else {}
 st.update(status='running',scope='3 existing pilot flights; exact raw-frame pair (k-10,k); zero-latency GT-only diagnostic; no model/GPU/server',
           inputs={'baseline_sha256':EXPECTED_BASE,'reusable_relativeT_source_sha256':EXPECTED_SOURCE,'geometry_check':str(HERE/'geometry_check.json'),
                   'source_flights':list(ARCHIVES),'capacity_gate_output':cp.stdout.strip()},arms=st.get('arms',{}))
 atomic(st_path,st)
 patched,src_hash=patch_source();source=HERE/'source_exact_relative_translation.c';source.write_text(patched)
 st['patched_source_sha256']=sha(source);st['source_patch']='require an existing exact raw frame k-10 clone at event k; schedule k=10,20,...; count missing exact references; retain existing joint state update';atomic(st_path,st)
 pool=HERE/'pool';pool.mkdir(exist_ok=True)
 for q in pool.iterdir():
  if q.is_symlink() or q.is_file():q.unlink()
 for ep,p in ARCHIVES.items():(pool/(ep+'.zip')).symlink_to(Path(p).resolve())
 os.chdir(HERE)
 built={}
 for name,flags in ARMS.items():
  # Anchor uses original reusable source; intervention arms use the namespaced exact-frame fork.
  src=BASE_C if name=='anchor' else source
  rec=build(name,src,flags,st);built[name]=rec;st.setdefault('builds',{})[name]=rec;atomic(st_path,st)
 if built['anchor']['wasm_sha256']!=EXPECTED_BASE:raise RuntimeError(f'local frozen anchor reproduction mismatch {built["anchor"]["wasm_sha256"]}')
 st['anchor_reproduction']='passed byte-identical to frozen anchor';atomic(st_path,st)
 for name in ARMS:
  if name in st['arms'] and st['arms'][name].get('status')=='complete':continue
  score=rv.run_guest_fast(Path(built[name]['wasm_path']),pool,HERE/'runs',workers=1,name='rt_exact_'+name)
  data=json.loads(score.read_text());rows=data['rows']
  if len(rows)!=3 or any(not r.get('completed') or r.get('failure') or r.get('ate_full') is None or r.get('filled_full',0) for r in rows):
   raise RuntimeError(f'{name}: score rows incomplete/failed/filled')
  byep={r['episode']:float(r['ate_full']) for r in rows}
  if set(byep)!=set(ARCHIVES):raise RuntimeError(f'{name}: episode identity mismatch')
  diagnostics={}
  for ep in ARCHIVES:
   if name=='anchor':
    diagnostics[ep]={'relativeT_instrumentation':'disabled in byte-identical baseline'}
    continue
   logs=list((score.parent/ep/'report/logs').glob('*/stderr.txt'))
   if len(logs)!=1:raise RuntimeError(f'{name}/{ep}: expected one stderr log, got {len(logs)}')
   t=logs[0].read_text(errors='replace')
   if 'ORX nomatch' in t:raise RuntimeError(f'{name}/{ep}: GT identity lookup failed')
   import re
   rt=re.search(r'\nS1RTEXACT (\d+)\s*\nS1RT (\d+) (\d+) (\d+)((?: \d+){64})',t)
   if not rt:raise RuntimeError(f'{name}/{ep}: exact-RT diagnostics missing')
   ages=[int(x) for x in rt[5].split()]
   if name=='control':
    diagnostics[ep]={'relativeT_hook_disabled':True,'attempted':int(rt[2]),'accepted':int(rt[3]),'bad_clone_map':int(rt[4])}
    continue
   events=[(int(a),int(b)) for a,b in re.findall(r'^RT_EVENT (\d+) (\d+)$',t,re.M)]
   skips=[(int(a),int(b)) for a,b in re.findall(r'^RT_SKIP (\d+) (\d+)$',t,re.M)]
   if len(events)!=int(rt[2]) or len(skips)!=int(rt[1]) or len(events)+len(skips)!=119 or any(k%10 or k-j!=10 for k,j in events+skips):raise RuntimeError(f'{name}/{ep}: event pair schedule invalid')
   diagnostics[ep]={'event_pairs_raw_frame':events,'skipped_pairs_raw_frame':skips,'exact_reference_missing':int(rt[1]),'attempted':int(rt[2]),'accepted':int(rt[3]),'bad_clone_map':int(rt[4]),
                    'actual_age_histogram':ages,'exact_age_10_only':all(a==0 or i==10 for i,a in enumerate(ages)),
                    'ORV_lookup_line':next((x.strip() for x in t.splitlines() if x.startswith('ORV ')),None),
                    'gravity_diag_line':next((x.strip() for x in t.splitlines() if x.startswith('ORG ')),None)}
   if name in ('perfect_rt','tilt_perfect_rt'):
    if diagnostics[ep]['accepted']!=diagnostics[ep]['attempted'] or diagnostics[ep]['bad_clone_map'] or not diagnostics[ep]['exact_age_10_only']:
     raise RuntimeError(f'{name}/{ep}: exact pair/acceptance gate failed: {diagnostics[ep]}')
    if diagnostics[ep]['attempted']+diagnostics[ep]['exact_reference_missing']!=119:
     raise RuntimeError(f'{name}/{ep}: fixed schedule accounting did not total 119 events')
  st['arms'][name]={'status':'complete','score_path':str(score),'wasm_sha256':built[name]['wasm_sha256'],'ate_by_episode_m':byep,
                    'mean_ate_m':float(np.mean(list(byep.values()))),'diagnostics':diagnostics,'workers':1}
  if name=='control':
   # Compare exact no-op intervention control against the newly run anchor on identical zip bytes.
   anchor=st['arms'].get('anchor')
   if anchor is None or byep!=anchor['ate_by_episode_m']:raise RuntimeError('OR=1 disabled trajectory identity failed 3/3')
   st['or1_disabled_identity']='exact per-episode ATE on 3/3'
  atomic(st_path,st)
 if 'perfect_rt' in st['arms'] and 'tilt_perfect_rt' in st['arms']:
  mismatch={}
  for ep in ARCHIVES:
   a=st['arms']['perfect_rt']['diagnostics'][ep];b=st['arms']['tilt_perfect_rt']['diagnostics'][ep]
   same=(a['event_pairs_raw_frame']==b['event_pairs_raw_frame'] and a['skipped_pairs_raw_frame']==b['skipped_pairs_raw_frame'])
   mismatch[ep]={'same_attempted_and_skipped_pairs':same,'perfect_rt_applied':len(a['event_pairs_raw_frame']),'tilt_rt_applied':len(b['event_pairs_raw_frame']),
                 'common_applied_pairs':len(set(map(tuple,a['event_pairs_raw_frame'])) & set(map(tuple,b['event_pairs_raw_frame'])))}
  all_same=all(x['same_attempted_and_skipped_pairs'] for x in mismatch.values())
  st['shared_schedule_gate']='passed' if all_same else 'failed_pair_availability_changes_with_estimator_state'
  st['pair_schedule_comparison_valid']=all_same
  st['pair_schedule_by_flight']=mismatch
 st.update(status='complete',finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),elapsed_seconds=time.time()-started,
          interpretation='3-flight correctness/smoke only; no broad efficacy or learned-model claim')
 atomic(st_path,st)
 print(json.dumps({'status':st['status'],'elapsed_seconds':st['elapsed_seconds'],'arm_means':{k:v['mean_ate_m'] for k,v in st['arms'].items()},'out':str(st_path)},indent=2))

def main():
 global started
 ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--run',action='store_true');g.add_argument('--status',action='store_true');a=ap.parse_args()
 if a.status:
  p=HERE/'status.json';print(p.read_text() if p.exists() else '{"status":"not_started"}');return
 started=time.time();run()
if __name__=='__main__':main()
