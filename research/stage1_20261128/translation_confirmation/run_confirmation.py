#!/usr/bin/env python3
"""Resumable, independent confirmation on the frozen round4 24-flight manifest."""
import fcntl, hashlib, json, os, re, shutil, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
EECS=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
S=Path('/data/backups/rganapa/Sebastian'); G=S/'gen3'
MAN=ROOT/'confirm_manifest.json'
FROZEN=G/'research/round4_20261127/strong/confirm_manifest.json'
BUILD=G/'research/i3/builds'
BASE=BUILD/'s1rt_or0/solution.wasm'
SRC=S/'tmp/stage1_relative_translation.c'
SOURCE_HASH='8e946e63bf7c9e008bf3e3e68d43978bbada3041c24c3f02d067074e43df8537'
OR0_HASH='1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'
MAN_HASH='e50e86b0d245175ccbe5e94b94c6cf56f8106a6d95ce14bcf449bcf6929064c9'
BASEFLAGS=(BUILD/'s1rt_or0/flags.txt').read_text().strip()
ARMS={
 'control': {'sha':'1c8daed2afc412267393fc2dc5a91075d214497c2902df47e12855d96c882d19','attempts':0},
 'perfect': {'sha':'3cdb160123b665d76876180fac85cab02759519aa7eb93f165ed8e27bd78a7de','attempts':119},
 'white05': {'sha':'79ca6a0c5a323234f016ce44967408413139444255274ce8243d951e44e7e2a8','attempts':119},
 'white10': {'sha':'4042da09c753b142eab1f39237e7fbf3cc8c29c1c856073d74f96b0bca85fc45','attempts':119},
}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(st):
 p=ROOT/'status.json'; t=p.with_suffix('.json.tmp'); t.write_text(json.dumps(st,indent=2)+'\n');t.replace(p)
def verify_or0():
 if sha(BASE)!=OR0_HASH: raise RuntimeError('OR=0 baseline WASM hash mismatch')
 if sha(BUILD/'s1rt_or0/solution.wasm')!=OR0_HASH: raise RuntimeError('OR=0 build mismatch')
 if (BUILD/'s1rt_or0/flags.txt').read_text().split()!=BASEFLAGS.split(): raise RuntimeError('OR=0 flags mismatch')
 if sha(SRC)!=SOURCE_HASH or sha(BUILD/'s1rt_or0/src/solution.c')!=SOURCE_HASH: raise RuntimeError('OR=0 source provenance mismatch')
 return {'or0_sha256':OR0_HASH,'source_sha256':SOURCE_HASH,'or0_flags':BASEFLAGS}
def expected_flags(name):
 suffix={
 'control':'OR=1 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002',
 'perfect':'OR=1 OR_RT_ON=1 OR_RT=0 OR_NK=0 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002',
 'white05':'OR=1 OR_RT_ON=1 OR_RT=0.05 OR_NK=1 OR_NT=0 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002',
 'white10':'OR=1 OR_RT_ON=1 OR_RT=0.10 OR_NK=1 OR_NT=0 OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002'}[name]
 return (BASEFLAGS+' '+suffix).strip()
def verify_arm(name):
 gate=verify_or0(); p=BUILD/('s1rt_'+name)
 flags=(p/'flags.txt').read_text().strip()
 if flags.split()!=expected_flags(name).split(): raise RuntimeError(name+' exact flags mismatch')
 if sha(p/'src/solution.c')!=SOURCE_HASH: raise RuntimeError(name+' source provenance mismatch')
 if sha(p/'solution.wasm')!=ARMS[name]['sha']: raise RuntimeError(name+' immutable WASM hash mismatch')
 gate.update(arm=name,arm_sha256=ARMS[name]['sha'],flags=flags);return gate
def rows_from_scores(path):
 d=json.loads(Path(path).read_text()); rows=d.get('rows',[])
 if len(rows)!=24 or any(not r.get('completed') or r.get('failure') or r.get('error') or r.get('ate_full') is None or r.get('filled_full',0) for r in rows):
  raise RuntimeError('incomplete/error/nonzero-filled report: '+str(path))
 return d,rows
def diag(score,episode):
 logs=list((score.parent/episode/'report/logs').glob('*/stderr.txt')); found=[]
 for p in logs:
  for m in re.finditer(r'S1RT (\d+) (\d+) (\d+)((?: \d+){64})',p.read_text(errors='replace')):
   found.append({'attempted':int(m[1]),'accepted':int(m[2]),'bad_clone_map':int(m[3]),'actual_age_histogram':[int(v) for v in m[4].split()]})
 if not found or any(x!=found[0] for x in found): raise RuntimeError('missing or inconsistent S1RT diagnostic: '+episode)
 return found[0]
def validate_diag(name,score,rows):
 exp=ARMS[name]['attempts']; out={}
 for r in rows:
  d=diag(score,r['episode']);h=d['actual_age_histogram']
  if d['attempted']!=exp or d['accepted']!=exp or d['bad_clone_map']!=0 or sum(h)!=exp: raise RuntimeError(f'{name}/{r["episode"]} invalid counts: {d}')
  if exp and any(n and i not in (8,10,12) for i,n in enumerate(h)): raise RuntimeError(f'{name}/{r["episode"]} age bin invalid: {d}')
  out[r['episode']]=d
 return out
def bootstrap(deltas,scenes,seed=20261128,nboot=10000):
 import numpy as np
 groups={s:[d for d,x in zip(deltas,scenes) if x==s] for s in sorted(set(scenes))};keys=list(groups);rng=np.random.default_rng(seed);v=np.empty(nboot)
 for i in range(nboot): v[i]=np.mean([x for j in rng.integers(0,len(keys),len(keys)) for x in groups[keys[j]]])
 return [float(x) for x in np.percentile(v,[2.5,97.5])],len(keys)
def summarize(base,variant,manifest):
 import numpy as np
 b={r['episode']:r for r in base};v={r['episode']:r for r in variant};meta={r['id']:{'class':r['cls']} for r in manifest}
 if set(b)!=set(v) or set(b)!=set(meta): raise RuntimeError('confirmation episodes not paired exactly')
 scenes={e:b[e]['scene'] for e in b}; ds={e:v[e]['ate_full']-b[e]['ate_full'] for e in b}
 ci,ns=bootstrap(list(ds.values()),[scenes[e] for e in ds])
 z={'n':len(b),'baseline_mean':float(np.mean([x['ate_full'] for x in b.values()])),'variant_mean':float(np.mean([x['ate_full'] for x in v.values()])),
 'baseline_median':float(np.median([x['ate_full'] for x in b.values()])),'variant_median':float(np.median([x['ate_full'] for x in v.values()])),
 'baseline_worst':float(max(x['ate_full'] for x in b.values())),'variant_worst':float(max(x['ate_full'] for x in v.values())),
 'paired_delta_mean':float(np.mean(list(ds.values()))),'paired_ci95_cluster_actual_scene':ci,'actual_scene_count':ns,'classes':{}}
 for cls in sorted({m['class'] for m in meta.values()}):
  eps=[e for e in b if meta[e]['class']==cls]; d=[ds[e] for e in eps];ss=[scenes[e] for e in eps]; c,n=bootstrap(d,ss,seed=20261128+len(cls))
  z['classes'][cls]={'n':len(eps),'baseline_mean':float(np.mean([b[e]['ate_full'] for e in eps])),'baseline_median':float(np.median([b[e]['ate_full'] for e in eps])),'baseline_worst':float(max(b[e]['ate_full'] for e in eps)),
   'variant_mean':float(np.mean([v[e]['ate_full'] for e in eps])),'variant_median':float(np.median([v[e]['ate_full'] for e in eps])),'variant_worst':float(max(v[e]['ate_full'] for e in eps)),
   'paired_delta_mean':float(np.mean(d)),'paired_ci95_cluster_actual_scene':c,'actual_scene_count':n}
 return z
def main():
 lock=(ROOT/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if sha(FROZEN)!=MAN_HASH or sha(MAN)!=MAN_HASH: raise RuntimeError('frozen confirmation manifest hash mismatch')
 manifest=json.loads(MAN.read_text());
 if len(manifest)!=24: raise RuntimeError('confirmation manifest must contain 24 episodes')
 if any(not Path(r['source']).is_file() for r in manifest): raise RuntimeError('confirmation archive missing')
 st=json.loads((ROOT/'status.json').read_text()) if (ROOT/'status.json').exists() else {}
 if st.get('status')=='complete': print('already complete');return
 st.update(status='running',pid=os.getpid(),started=st.get('started',time.time()),scope='Independent frozen 24-flight confirmation; zero latency; diagnostic GT only; two workers max',manifest_sha256=MAN_HASH,arms=st.get('arms',{}));atomic(st)
 try:
  os.environ.update(VIOBENCH_PNG_CACHE='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  sys.path.insert(0,str(EECS));from research.single_model import run_variant as rv
  # Dedicated confirmation pool with manifest-preserved IDs as report episode names.
  pool=ROOT/'pool';pool.mkdir(exist_ok=True)
  for p in pool.iterdir(): p.unlink()
  for r in manifest: (pool/(r['id']+'.zip')).symlink_to(Path(r['source']).resolve())
  base_gate=verify_or0(); st['or0_gate']=base_gate; st['active_arm']='baseline';atomic(st)
  bp=rv.run_guest_fast(BASE,pool,ROOT/'runs',workers=2,name='confirm_or0')
  bd,brows=rows_from_scores(bp)
  if bd['guest']['sha256']!=OR0_HASH or bd['guest']['video'] is not False: raise RuntimeError('baseline score WASM/evaluator provenance mismatch')
  if {Path(x).name for x in bd['guest']['archives']}!={r['id']+'.zip' for r in manifest}: raise RuntimeError('baseline episode archive names mismatch')
  for r in manifest:
   if sha(r['source'])!=sha(pool/(r['id']+'.zip')): raise RuntimeError('baseline archive bytes mismatch')
  st['baseline']={'score':str(bp),'n':24,'wasm_sha256':OR0_HASH,'evaluated_on_confirm_manifest':True,'archive_sha256_verified':True};st['status']='baseline_complete';atomic(st)
  bybase={r['episode']:r for r in brows}
  for name in ('control','perfect','white05','white10'):
   prov=verify_arm(name);st['active_arm']=name;st['provenance_before_arm']=prov;atomic(st)
   score=rv.run_guest_fast(BUILD/('s1rt_'+name)/'solution.wasm',pool,ROOT/'runs',workers=2,name='confirm_'+name)
   data,rows=rows_from_scores(score)
   if data['guest']['sha256']!=ARMS[name]['sha']: raise RuntimeError(name+' score WASM hash mismatch')
   if {Path(x).name for x in data['guest']['archives']}!={r['id']+'.zip' for r in manifest}: raise RuntimeError(name+' report archive list mismatch')
   diagnostics=validate_diag(name,score,rows)
   if name=='control' and any(r['ate_full']!=bybase[r['episode']]['ate_full'] for r in rows): raise RuntimeError('control-baseline exact ATE identity failed on confirmation 24/24')
   st['arms'][name]={'score':str(score),'n':24,'wasm_sha256':ARMS[name]['sha'],'provenance_before_arm':prov,'diagnostics':diagnostics,'summary':summarize(brows,rows,manifest)}
   if name=='control': st['control_identity_gate']='exact ATE on confirmation 24/24'
   st['status']='running';atomic(st)
  st.update(status='complete',finished=time.time(),note='Generic manifest classes are broad labels, not perfect actual-mesh IDs; episodes are disjoint from screen, but scenes overlap, so not unseen-environment evidence.');atomic(st)
 except BaseException as e:
  st.update(status='failed',error=repr(e),updated=time.time());atomic(st);raise
if __name__=='__main__':main()
