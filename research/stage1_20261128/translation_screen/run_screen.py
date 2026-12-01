#!/usr/bin/env python3
"""Resumable matched 24-flight relative-translation screen; diagnostic GT only."""
import hashlib,json,os,re,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
EECS=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
S=Path('/data/backups/rganapa/Sebastian'); G=S/'gen3'
MAN=G/'research/round4_20261127/strong/screen_manifest.json'
PILOT=EECS/'research/stage1_20261128/relative_translation/status.json'
PILOT_SRC=S/'tmp/stage1_relative_translation.c'
BASE=G/'agents/anchors/builds/snace6e1/solution.wasm'
OR0=G/'research/i3/builds/s1rt_or0/solution.wasm'
BUILDROOT=G/'research/i3/builds'
EXPECTED_OR0='1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'
BASEFLAGS=(G/'agents/anchors/builds/snace6e1/flags.txt').read_text().strip()
SOURCE_HASH='8e946e63bf7c9e008bf3e3e68d43978bbada3041c24c3f02d067074e43df8537'
ARMS={
 'control': {'flags': BASEFLAGS+' OR=1 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002','sha':'1c8daed2afc412267393fc2dc5a91075d214497c2902df47e12855d96c882d19','attempts':0},
 'perfect': {'flags': BASEFLAGS+' OR=1 OR_RT_ON=1 OR_RT=0 OR_NK=0 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002','sha':'3cdb160123b665d76876180fac85cab02759519aa7eb93f165ed8e27bd78a7de','attempts':119},
 'white05': {'flags': BASEFLAGS+' OR=1 OR_RT_ON=1 OR_RT=0.05 OR_NK=1 OR_NT=0 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002','sha':'79ca6a0c5a323234f016ce44967408413139444255274ce8243d951e44e7e2a8','attempts':119},
 'white10': {'flags': BASEFLAGS+' OR=1 OR_RT_ON=1 OR_RT=0.10 OR_NK=1 OR_NT=0 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002','sha':'4042da09c753b142eab1f39237e7fbf3cc8c29c1c856073d74f96b0bca85fc45','attempts':119},
}
BASELINE_SCORE=EECS/'research/stage1_20261128/small_cnn/evals/screen/baseline-1a169f28/scores.json'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(obj):
 p=ROOT/'status.json'; tmp=p.with_suffix('.json.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)
def verify_or0():
 if sha(OR0)!=EXPECTED_OR0: raise RuntimeError('OR=0 hash gate failed')
 if sha(BASE)!=EXPECTED_OR0: raise RuntimeError('immutable baseline changed')
 if (BUILDROOT/'s1rt_or0/flags.txt').read_text().split()!=BASEFLAGS.split(): raise RuntimeError('OR=0 flags/provenance mismatch')
 if sha(PILOT_SRC)!=SOURCE_HASH: raise RuntimeError('pilot source hash changed')
 if sha(BUILDROOT/'s1rt_or0/src/solution.c')!=SOURCE_HASH: raise RuntimeError('OR=0 build source provenance mismatch')
 return {'or0_sha256':sha(OR0),'baseline_sha256':sha(BASE),'source_sha256':sha(PILOT_SRC)}
def verify_arm(name):
 gate=verify_or0()
 p=BUILDROOT/('s1rt_'+name); meta=ARMS[name]
 flags=(p/'flags.txt').read_text().strip()
 if flags.split()!=meta['flags'].split(): raise RuntimeError(name+' exact flags mismatch')
 if sha(p/'src/solution.c')!=SOURCE_HASH: raise RuntimeError(name+' source provenance mismatch')
 if sha(p/'solution.wasm')!=meta['sha']: raise RuntimeError(name+' frozen WASM hash mismatch')
 gate.update(arm=name,arm_sha256=meta['sha'],flags=flags)
 return gate
def pool_screen(rows):
 dest=ROOT/'pool'
 for q in dest.iterdir():
  if q.is_symlink() or q.is_file():q.unlink()
 for r in rows:(dest/Path(r['source']).name).symlink_to(Path(r['source']).resolve())
 return dest
def parse_diag(score,episode):
 logs=list((score.parent/episode/'report/logs').glob('*/stderr.txt'))
 found=[]
 for f in logs:
  for m in re.finditer(r'S1RT (\d+) (\d+) (\d+)((?: \d+){64})',f.read_text(errors='replace')):
   found.append({'attempted':int(m[1]),'accepted':int(m[2]),'bad_clone_map':int(m[3]),'actual_age_histogram':[int(v) for v in m[4].split()]})
 if not found: raise RuntimeError(f'missing S1RT diagnostic for {episode}')
 if any(x!=found[0] for x in found): raise RuntimeError(f'inconsistent duplicate diagnostics for {episode}')
 return found[0]
def validate_diag(name,score,rows):
 expect=ARMS[name]['attempts']; details={}
 for r in rows:
  d=parse_diag(score,r['episode']); h=d['actual_age_histogram']
  if d['attempted']!=expect or d['accepted']!=expect or d['bad_clone_map']!=0 or sum(h)!=expect:
   raise RuntimeError(f'{name}/{r["episode"]} invalid RT counts: {d}')
  if expect and any(n and i not in (8,10,12) for i,n in enumerate(h)):
   raise RuntimeError(f'{name}/{r["episode"]} unexpected age bins: {d}')
  details[r['episode']]=d
 return details
def load_rows(path,expected_n):
 x=json.loads(Path(path).read_text());rows=x['rows']
 if len(rows)!=expected_n or any(not r.get('completed') or r.get('failure') or r.get('ate_full') is None or r.get('filled_full',0) for r in rows):
  raise RuntimeError(f'incomplete or failed scores: {path}')
 return x,rows
def bootstrap_ci(deltas,scenes,seed=20261128,nboot=10000):
 import numpy as np
 groups={s:[d for d,ss in zip(deltas,scenes) if ss==s] for s in sorted(set(scenes))}
 keys=list(groups); rng=np.random.default_rng(seed); vals=np.empty(nboot)
 for i in range(nboot):
  take=rng.integers(0,len(keys),len(keys)); sample=[v for j in take for v in groups[keys[j]]]
  vals[i]=np.mean(sample)
 return [float(x) for x in np.percentile(vals,[2.5,97.5])],len(keys)
def summarize(base,variant,manifest):
 import numpy as np
 b={r['episode']:r for r in base};v={r['episode']:r for r in variant}; meta={Path(r['source']).stem:{'class':r['cls']} for r in manifest}
 if set(b)!=set(v) or set(b)!={Path(r['source']).stem for r in manifest}: raise RuntimeError('episode pairing differs')
 scenes={e:b[e]['scene'] for e in b};deltas={e:v[e]['ate_full']-b[e]['ate_full'] for e in b}
 groupci,ng=bootstrap_ci(list(deltas.values()),[scenes[e] for e in deltas])
 result={'n':len(b),'baseline_mean':float(np.mean([r['ate_full'] for r in b.values()])),'variant_mean':float(np.mean([r['ate_full'] for r in v.values()])),
         'paired_delta_mean':float(np.mean(list(deltas.values()))),'paired_ci95_cluster_actual_scene':groupci,'actual_scene_count':ng,
         'baseline_median':float(np.median([r['ate_full'] for r in b.values()])),'variant_median':float(np.median([r['ate_full'] for r in v.values()])),
         'classes':{},'actual_scenes':{}}
 for cls in sorted(set(x['class'] for x in meta.values())):
  eps=[e for e in b if meta[e]['class']==cls]; ds=[deltas[e] for e in eps]; ss=[scenes[e] for e in eps]
  ci,nsc=bootstrap_ci(ds,ss,seed=20261128+len(cls))
  result['classes'][cls]={'n':len(eps),'baseline_mean':float(np.mean([b[e]['ate_full'] for e in eps])),'baseline_median':float(np.median([b[e]['ate_full'] for e in eps])),'baseline_worst':float(max(b[e]['ate_full'] for e in eps)),
   'variant_mean':float(np.mean([v[e]['ate_full'] for e in eps])),'variant_median':float(np.median([v[e]['ate_full'] for e in eps])),'variant_worst':float(max(v[e]['ate_full'] for e in eps)),
   'paired_delta_mean':float(np.mean(ds)),'paired_ci95_cluster_actual_scene':ci,'actual_scene_count':nsc}
 for scene in sorted(set(scenes.values())):
  eps=[e for e in b if scenes[e]==scene]
  result['actual_scenes'][scene]={'n':len(eps),'paired_delta_mean':float(np.mean([deltas[e] for e in eps]))}
 return result

def main():
 import fcntl
 lock=(ROOT/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (ROOT/'status.json').exists():
  st=json.loads((ROOT/'status.json').read_text())
  if st.get('status')=='complete': print('already complete');return
 else: st={}
 st.update(status='running',pid=os.getpid(),started=time.time(),scope='24-flight screen only; zero latency; OR_RT_EV=10, OR_RT_SPAN=10',arms=st.get('arms',{}))
 atomic(st)
 try:
  import numpy as np
  os.environ.update(VIOBENCH_PNG_CACHE='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
  sys.path.insert(0,str(EECS));from research.single_model import run_variant as rv
  manifest=json.loads(MAN.read_text())
  if len(manifest)!=24:raise RuntimeError('screen manifest is not 24 flights')
  pool=pool_screen(manifest)
  # Reuse baseline only after verifying exact artifact, evaluator, episodes, full completion, and archive bytes.
  bd,base=load_rows(BASELINE_SCORE,24)
  if bd['guest']['sha256']!=EXPECTED_OR0 or bd['guest']['video'] is not False:raise RuntimeError('cached baseline wasm/evaluator provenance mismatch')
  if set(Path(x).name for x in bd['guest']['archives'])!={Path(r['source']).name for r in manifest}:raise RuntimeError('cached baseline episode set mismatch')
  for r in manifest:
   if sha(r['source'])!=sha(pool/Path(r['source']).name):raise RuntimeError('baseline archive differs from manifest')
  # Verify archive bytes through both the frozen manifest and cached baseline guest inputs.
  guest_arch={Path(x).name:x for x in bd['guest']['archives']}
  for r in manifest:
   q=Path(guest_arch[Path(r['source']).name])
   if sha(q)!=sha(r['source']):raise RuntimeError('cached baseline archive bytes differ from manifest')
  (ROOT/'runs/baseline').mkdir(parents=True,exist_ok=True)
  import shutil;shutil.copy2(BASELINE_SCORE,ROOT/'runs/baseline/scores.json')
  st['baseline']={'reused_from':str(BASELINE_SCORE),'local_copy':str(ROOT/'runs/baseline/scores.json'),'n':24,'sha256':EXPECTED_OR0,'episodes_verified_by_name_and_archive_sha':True}
  st['status']='baseline_verified';atomic(st)
  for name in ('control','perfect','white05','white10'):
   provenance=verify_arm(name);st['active_arm']=name;st['provenance_before_arm']=provenance;atomic(st)
   wasm=BUILDROOT/('s1rt_'+name)/'solution.wasm'
   score=rv.run_guest_fast(wasm,pool,ROOT/'runs',workers=2,name='s1rt_'+name)
   data,rows=load_rows(score,24)
   if data['guest']['sha256']!=ARMS[name]['sha']:raise RuntimeError(name+' score WASM hash mismatch')
   if set(Path(x).name for x in data['guest']['archives'])!={Path(r['source']).name for r in manifest}:raise RuntimeError(name+' screen episode set mismatch')
   diagnostics=validate_diag(name,score,rows)
   if name=='control':
    base_by={r['episode']:r for r in base}
    if any(r['ate_full']!=base_by[r['episode']]['ate_full'] for r in rows):raise RuntimeError('control-baseline exact identity failed on 24/24')
    st['control_identity_gate']='exact ATE on 24/24'
   st['arms'][name]={'score':str(score),'n':24,'wasm_sha256':ARMS[name]['sha'],'provenance_before_arm':provenance,'diagnostics':diagnostics,
    'summary':summarize(base,rows,manifest)}
   st['status']='running';atomic(st)
  st.update(status='complete',finished=time.time(),next_gate='Confirmation is conditional on review; no automatic confirmation')
 except BaseException as e:
  st.update(status='failed',error=repr(e),updated=time.time());atomic(st);raise
 finally: atomic(st)
if __name__=='__main__':main()
