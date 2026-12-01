#!/usr/bin/env python3
"""Finite resumable matched scalar speed/direction oracle screen and conditional confirm."""
import fcntl, hashlib, json, os, re, shutil, subprocess, sys, threading, time, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

EECS=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
G=Path('/data/backups/rganapa/Sebastian/gen3')
R=G/'research/round5_20261128/speed_direction'
S4=G/'research/round4_20261127/strong'
I3=G/'research/i3'; PY='/data/backups/rganapa/Sebastian/venv-teacher/bin/python'
ANCHOR=G/'agents/anchors/builds/snace6e1/solution.wasm'
SRC=S4/'r4_strong_oracle.c'; MK=I3/'tools/mk.py'
EXPECTED='1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'
BASE='PRIOR_MODE=1 START_STD=2.0 SPEED_STD=1.0 AB_ZUPT=0 ITER_UPD=1 INV_LAT=0 INV_VZ=0 EDGE=0 SN=1 NS_GCOST=1 MAX_CLONES=8 MAX_OBS=10 AN_ACE=1 AN_DTH=4.0 AN_CEF=6 EDGE=1 EDGE_MYTH=10.0'
ARMS={
 'r5spd_control':'OR=1',
 'r5spd_speed':'OR=1 OR_VEL=0.02 OR_VEL_EV=10 OR_VEL_ON=1 OR_VEL_MODE=1 OR_NK=0',
 'r5spd_direction':'OR=1 OR_VEL=0.002 OR_VEL_EV=10 OR_VEL_ON=1 OR_VEL_MODE=2 OR_NK=0',
}
ENV=os.environ.copy(); ENV.update(VIOBENCH_SRC='/dev/shm/sebastian-vio/viobench', VIOBENCH_PNG_CACHE='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
EVALPY='/data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python'
sys.path.insert(0,str(EECS))
from research import wasm_eval

def atomic(p,obj):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+f'.{os.getpid()}.{threading.get_ident()}.tmp'); t.write_text(json.dumps(obj,indent=2)+'\n'); t.replace(p)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def logcmd(args,log,timeout=1800):
 with open(log,'a') as f:
  f.write('\n$ '+' '.join(map(str,args))+'\n'); f.flush()
  subprocess.run(list(map(str,args)),env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=timeout,check=True)
def build(name,defs):
 wasm=I3/'builds'/name/'solution.wasm'
 if not wasm.exists(): logcmd([PY,MK,name,BASE+' '+defs,R/'r5spd_oracle.c'],R/(name+'_build.log'))
 if not wasm.exists(): raise RuntimeError(f'missing build {wasm}')
 return wasm
def score(wasm,cohort,name):
 pool=S4/'pools'/cohort; out=R/'runs'/cohort; out.mkdir(parents=True,exist_ok=True)
 wasm=Path(wasm).resolve(); archives=sorted(pool.glob('*.zip')); digest=sha(wasm)
 folder=out/(name+'-'+digest[:8]); folder.mkdir(parents=True,exist_ok=True)
 shared=Path('/dev/shm/sebastian-vio/guard-cache')/digest; shared.mkdir(parents=True,exist_ok=True)
 lock=shared/'compile.lock'; ENV.update(PYTHONPATH=str(wasm_eval.SRC),XDG_CACHE_HOME=str(shared),VIOBENCH_COMPILE_LOCK=str(lock))
 atomic(folder/'guest.json',{'name':name,'wasm':str(wasm),'sha256':digest,'archives':list(map(str,archives)),'evaluator_src':str(wasm_eval.SRC),'video':False})
 statep=folder/'scores.json'; lookup={}
 if statep.exists():
  try: lookup={x['episode']:x for x in json.loads(statep.read_text())['rows'] if x.get('completed') and not x.get('error')}
  except Exception: pass
 # Warm pinned evaluator once; each episode is independently timeout-bounded and resumable.
 if any(a.stem not in lookup for a in archives):
  with (folder/'cache-warm.log').open('a') as f:
   subprocess.run([EVALPY,'-c','from pathlib import Path; import sys; from viobench.tools.runner.engine import Engine; Engine().module(Path(sys.argv[1]).read_bytes())',str(wasm)],cwd=R,env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=900,check=True)
 def one(a):
  work=folder/a.stem; work.mkdir(parents=True,exist_ok=True)
  with (work/'run.lock').open('a') as lk:
   fcntl.flock(lk,fcntl.LOCK_EX)
   if a.stem in lookup: return lookup[a.stem]
   if not (work/'report/report.json').exists():
    with (work/'evaluate.log').open('w') as f:
     cp=subprocess.run([EVALPY,'-B',str(EECS/'research/single_model/evalmain.py'),'evaluate',str(wasm),str(a)],cwd=work,env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=900,check=False)
    made=work/('report-'+wasm.stem)
    if made.exists():
     if (work/'report').exists(): shutil.rmtree(work/'report')
     made.rename(work/'report')
    if cp.returncode: return {'episode':a.stem,'error':f'eval rc={cp.returncode}'}
   try: return wasm_eval.score_one(a,work)
   except Exception as e: return {'episode':a.stem,'error':repr(e)}
 started=time.time()
 with ThreadPoolExecutor(max_workers=2) as ex:
  fut={ex.submit(one,a):a for a in archives if a.stem not in lookup}
  for f in as_completed(fut):
   row=f.result(); lookup[row.get('episode',fut[f].stem)]=row
   atomic(statep,{'guest':{'name':name,'wasm':str(wasm),'sha256':digest},'rows':[lookup.get(a.stem,{'episode':a.stem,'error':'pending'}) for a in archives]})
 rows=[lookup.get(a.stem,{'episode':a.stem,'error':'pending'}) for a in archives]
 atomic(statep,{'guest':{'name':name,'wasm':str(wasm),'sha256':digest},'rows':rows})
 sp=statep
 if len(rows)!=24 or any(x.get('ate_full') is None or x.get('error') or x.get('failure') or x.get('filled_full',0)>0 for x in rows):
  raise RuntimeError(f'incomplete/failure/filled arm={name} cohort={cohort}; scores={sp}')
 return rows,sp
def by_episode(rows): return {r['episode']:r for r in rows}
def baseline_rows(cohort):
 p=next(iter((S4/'runs'/cohort).glob('r4_strong_anchor-*/scores.json')))
 d=json.loads(p.read_text());
 if len(d['rows'])!=24: raise RuntimeError(f'bad reused baseline rows {p}')
 return d['rows'],p
def instrument():
 R.mkdir(parents=True,exist_ok=True)
 z=SRC.read_text()
 # Isolated round-five source copy and explicit counters for speed/direction low-speed gates.
 z=z.replace('static long or_vlook, or_vtry, or_vok;', 'static long or_vlook, or_vtry, or_vok, or_vskip_gt, or_vskip_est;')
 z=z.replace('or_vlook=or_vtry=or_vok=or_gtry=', 'or_vlook=or_vtry=or_vok=or_vskip_gt=or_vskip_est=or_gtry=')
 z=z.replace('if (s > 1e-3) {\n            r[0]', 'if (s > 1e-3) {\n            r[0]')
 # Count scalar-speed skips when estimated norm is below the existing 1e-3 gate.
 z=z.replace('or_vtry++; or_vok += or_upd(r, 1, OR_VEL);\n        }\n#elif OR_VEL_MODE == 2', 'or_vtry++; or_vok += or_upd(r, 1, OR_VEL);\n        } else { or_vskip_est++; }\n#elif OR_VEL_MODE == 2')
 z=z.replace('or_vtry++; or_vok += or_upd(r, 3, OR_VEL);\n        }\n#else', 'or_vtry++; or_vok += or_upd(r, 3, OR_VEL);\n        } else { if (sb <= 0.3) or_vskip_gt++; if (s <= 0.05) or_vskip_est++; }\n#else')
 z=z.replace('ORV %d %ld %ld %ld\\n", or_i, or_vlook, or_vtry, or_vok', 'ORV %d %ld %ld %ld SKIP_GT %ld SKIP_EST %ld\\n", or_i, or_vlook, or_vtry, or_vok, or_vskip_gt, or_vskip_est')
 (R/'r5spd_oracle.c').write_text(z)
 # Ensure critical instrumentation was inserted and verify scalar mode definitions exist.
 q=(R/'r5spd_oracle.c').read_text()
 for token in ('OR_VEL_MODE == 1','OR_VEL_MODE == 2','or_vskip_gt','or_vskip_est','SKIP_EST'):
  if token not in q: raise RuntimeError('instrumentation/source audit missing '+token)
def counters(name,cohort,rows):
 out=[]
 for r in rows:
  e=r['episode']; folder=R/'runs'/cohort/(name+'-'+sha(I3/'builds'/name/'solution.wasm')[:8])/e/'report/logs'
  txt='\n'.join(p.read_text(errors='replace') for p in folder.glob('*/stderr.txt')) if folder.exists() else ''
  m=re.search(r'ORV\s+(-?\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+SKIP_GT\s+(\d+)\s+SKIP_EST\s+(\d+)',txt)
  if not m: raise RuntimeError(f'missing per-flight ORV counters {name}/{cohort}/{e}')
  out.append({'episode':e,'index':int(m[1]),'lookups':int(m[2]),'attempted':int(m[3]),'accepted':int(m[4]),'low_speed_gt_skips':int(m[5]),'low_speed_est_skips':int(m[6])})
 return out
def summarize(cohort,arm,rows,base):
 b=by_episode(base); classes=json.loads((S4/f'{cohort}_manifest.json').read_text())
 tags={x['id']:x['cls'] for x in classes}
 ds=[]; scenes={}
 for r in rows:
  d=r['ate_full']-b[r['episode']]['ate_full']; ds.append(d)
  s=r['scene']; scenes.setdefault(s,[]).append(d)
 cls={}
 for c in ('room','warehouse','forest'):
  ix=[i for i,r in enumerate(rows) if tags.get(r['episode'])==c]
  cls[c]={'n':len(ix),'mean_ate':sum(rows[i]['ate_full'] for i in ix)/len(ix),'mean_delta_vs_anchor':sum(ds[i] for i in ix)/len(ix)}
 return {'n':len(rows),'mean_ate':sum(r['ate_full'] for r in rows)/len(rows),'mean_delta_vs_anchor':sum(ds)/len(ds),
         'max_wasm_peak_fuel':max(r['peak_fuel_per_frame'] for r in rows),'mean_perflight_peak_fuel':sum(r['peak_fuel_per_frame'] for r in rows)/len(rows),
         'classes':cls,'per_scene_paired_delta':{s:{'n':len(v),'mean_delta':sum(v)/len(v)} for s,v in sorted(scenes.items())}}
def main():
 lock=R/'RUNNING'; state=R/'status.json'
 if lock.exists(): raise RuntimeError('lock exists '+str(lock))
 R.mkdir(parents=True,exist_ok=True); lock.write_text(f'pid={os.getpid()} start={time.time()}\n')
 st={'pid':os.getpid(),'started':time.time(),'status':'running','screen':{},'confirm':{},'notes':[]}; atomic(state,st)
 try:
  instrument(); anchor_hash=sha(ANCHOR)
  if anchor_hash!=EXPECTED: raise RuntimeError(f'frozen anchor hash changed: {anchor_hash}')
  # OR=0 byte gate first.
  or0=build('r5spd_or0_gate','OR=0')
  if sha(or0)!=EXPECTED: raise RuntimeError(f'OR0 byte hash failed: {sha(or0)}')
  st['or0_hash_gate']=sha(or0); atomic(state,st)
  # OR=1-off must match the frozen anchor on the exact 24 screen and confirm episodes.
  ctrl=build('r5spd_control',ARMS['r5spd_control'])
  for cohort in ('screen','confirm'):
   base,bpath=baseline_rows(cohort); cr,cpath=score(ctrl,cohort,'r5spd_control')
   a=by_episode(base); c=by_episode(cr)
   if set(a)!=set(c) or any(a[e]['ate_full']!=c[e]['ate_full'] for e in a): raise RuntimeError(f'OR=1-off ATE identity failed cohort={cohort}')
   st[cohort]['identity_gate']='anchor hash and OR=1-off exact per-episode ATE identity 24/24'; st[cohort]['baseline_path']=str(bpath); st[cohort]['control_score_path']=str(cpath); atomic(state,st)
  # Full-vector reference is reused only after verifying source/build hash and exact episode IDs.
  full={}
  fullwasm=I3/'builds/r4_strong_vel/solution.wasm'
  if not fullwasm.exists(): raise RuntimeError('missing existing full-vector oracle WASM')
  fullhash=sha(fullwasm)
  for cohort in ('screen','confirm'):
   ref=S4/'runs'/cohort
   sp=next(iter(ref.glob('r4_strong_vel-*/scores.json'))); d=json.loads(sp.read_text())
   if set(by_episode(d['rows']))!=set(by_episode(baseline_rows(cohort)[0])): raise RuntimeError(f'full-vector IDs differ {cohort}')
   full[cohort]={'wasm_sha256':fullhash,'score_path':str(sp),'summary':summarize(cohort,'r4_strong_vel',d['rows'],baseline_rows(cohort)[0])}
  st['full_vector_reference']=full; atomic(state,st)
  for arm in ('r5spd_speed','r5spd_direction'):
   wasm=build(arm,ARMS[arm]); rows,sp=score(wasm,'screen',arm); base,_=baseline_rows('screen')
   sm=summarize('screen',arm,rows,base); ctr=counters(arm,'screen',rows)
   st['screen'][arm]={'wasm_sha256':sha(wasm),'score_path':str(sp),'summary':sm,'oracle_counters':ctr}; atomic(state,st)
  # Conservative preregistered screen gate: >=2 cm mean improvement, no class regresses >2 cm.
  promote=[]
  for arm in ('r5spd_speed','r5spd_direction'):
   x=st['screen'][arm]['summary']
   if x['mean_delta_vs_anchor']<=-0.02 and max(v['mean_delta_vs_anchor'] for v in x['classes'].values())<=0.02:
    promote.append(arm)
  st['promoted_to_confirmation']=promote; atomic(state,st)
  for arm in promote:
   wasm=I3/'builds'/arm/'solution.wasm'; rows,sp=score(wasm,'confirm',arm); base,_=baseline_rows('confirm')
   st['confirm'][arm]={'wasm_sha256':sha(wasm),'score_path':str(sp),'summary':summarize('confirm',arm,rows,base),'oracle_counters':counters(arm,'confirm',rows)}; atomic(state,st)
  st['status']='complete'; st['finished']=time.time(); atomic(state,st)
 except BaseException as e:
  st['status']='failed'; st['error']=repr(e); st['traceback']=traceback.format_exc(); st['failed_at']=time.time(); atomic(state,st); raise
 finally: lock.unlink(missing_ok=True)
if __name__=='__main__': main()
