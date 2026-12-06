#!/usr/bin/env python3
"""Resumable matched public VAL fixed-clone diagnostic; never inference."""
import os,sys,json,hashlib,time,subprocess,shutil,re,traceback,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); HERE=Path(__file__).resolve().parent
FIX=ROOT/'research/stage2_translation_full/high_compute_audit/relative_translation_oracle/fixed_schedule'
G=Path('/data/backups/rganapa/Sebastian/gen3'); STRONG=G/'research/round4_20261127/strong'
EVAL='/data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python'
os.environ.update(VIOBENCH_SRC='/dev/shm/sebastian-vio/viobench',VIOBENCH_PNG_CACHE='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH='/dev/shm/sebastian-vio/viobench')
sys.path.insert(0,str(ROOT)); from research import wasm_eval as w
from viobench.tools.geometry import poses_to_matrices

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(f'.{os.getpid()}.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');t.replace(p)
def prepare():
 sys.path.insert(0,str(FIX));import run_fixed_schedule as fix
 if sha(fix.SOURCE)!=fix.EXPECTED_SOURCE: raise RuntimeError('fixed source hash mismatch')
 for n in ('fixed_control','fixed_perfect_rt','fixed_tilt_perfect_rt'):
  rec=json.loads((FIX/'builds'/n/'receipt.json').read_text());p=Path(rec['wasm_path'])
  if sha(p)!=rec['wasm_sha256'] or rec['flags']!=fix.ARMS[n] or rec['source_sha256']!=fix.EXPECTED_SOURCE: raise RuntimeError('build receipt mismatch '+n)
 # Rotation branch is modified in a local source copy to require the same exact reference frame.
 s=fix.SOURCE.read_text(); old='int c = or_clone_age(OR_ROT_AGE); if (c < 0) { or_rmiss++; goto rot_done; }'
 new='int c=-1; for(int ci=0;ci<nclones;ci++) if(or_cfr[clones[ci].id & 1023]==or_k-OR_ROT_AGE) { if(c>=0) { c=-1; break; } c=ci; } if (c < 0) { or_rmiss++; goto rot_done; }'
 if s.count(old)!=1:raise RuntimeError('rotation patch mismatch')
 (HERE/'source.c').write_text(s.replace(old,new))
 fix.HERE=HERE; fix.SOURCE=HERE/'source.c';(HERE/'CMakeLists.template').write_bytes((FIX/'CMakeLists.template').read_bytes())
 flags=fix.ARMS['fixed_tilt_perfect_rt']+' OR_ROT_ON=1 OR_ROT_MODE=1 OR_ROT_AGE=10 OR_ROT_EV=10 OR_ROT_T0=10 OR_ROT=0.002 OR_ROT_NK=0'
 fourth=fix.build('relative_rotation',flags)
 return {'control':str(FIX/'builds/fixed_control/solution.wasm'),'translation':str(FIX/'builds/fixed_perfect_rt/solution.wasm'),'translation_tilt':str(FIX/'builds/fixed_tilt_perfect_rt/solution.wasm'),'translation_tilt_rotation':fourth['wasm_path']},fourth

def one(a,wasm,folder,arm):
 work=folder/a.stem;work.mkdir(parents=True,exist_ok=True)
 with (work/'run.lock').open('a') as lk:
  fcntl.flock(lk,fcntl.LOCK_EX)
  report=work/'report/report.json'
  if not report.exists():
   with (work/'evaluate.log').open('w') as f:
    p=subprocess.run([EVAL,'-B',str(ROOT/'research/single_model/evalmain.py'),'evaluate',str(wasm),str(a)],cwd=work,env=os.environ,stdout=f,stderr=subprocess.STDOUT,timeout=900)
   made=work/('report-'+Path(wasm).stem)
   if made.exists():
    if (work/'report').exists():shutil.rmtree(work/'report')
    made.rename(work/'report')
   if p.returncode:raise RuntimeError(f'{a.stem}: evaluator exit {p.returncode}')
  row=w.score_one(a,work)
  if not row.get('completed') or row.get('failure') or row.get('filled_full') or row.get('ate_full') is None:raise RuntimeError(f'{a.stem}: bad score {row}')
  e=w.read_episode(a,frames='none');est=w.load_estimates(next((work/'report/logs').glob('*/estimate.tum')),e.frame_times);truth=e.ground_truth_state()
  # Error in camera-0 coordinates, rotated to the dataset world frame. Dataset world z is vertical.
  R=poses_to_matrices(e.camera_poses_world()[:1])[0,:3,:3];err=(est[:,:3]-truth[:,:3])@R.T
  row['horizontal_rmse_m']=float(np.sqrt(np.mean(np.sum(err[:,:2]**2,axis=1))));row['vertical_rmse_m']=float(np.sqrt(np.mean(err[:,2]**2)))
  if abs(row['ate_full']**2-row['horizontal_rmse_m']**2-row['vertical_rmse_m']**2)>1e-8:raise RuntimeError('ATE decomposition failed')
  t=next((work/'report/logs').glob('*/stderr.txt')).read_text(errors='replace')
  if 'ORX nomatch' in t:raise RuntimeError('GT lookup failure '+a.stem)
  rt=re.search(r'S1RTEXACT (\d+)\s+S1RT (\d+) (\d+) (\d+)',t); org=re.search(r'ORG (\d+) (\d+) [^ ]+ ORR (\d+) (\d+) ',t);orc=re.search(r'ORC (\d+) (\d+) (\d+)((?: \d+){16})',t)
  if not rt or not org or not orc:raise RuntimeError('missing diagnostics '+a.stem)
  events=[tuple(map(int,x)) for x in re.findall(r'^RT_EVENT (\d+) (\d+)$',t,re.M)];skips=re.findall(r'^RT_SKIP (\d+) (\d+)$',t,re.M)
  if arm!='control' and (events!=[(k,k-10) for k in range(10,1200,10)] or skips or tuple(map(int,rt.groups()))!=(0,119,119,0)):raise RuntimeError('RT pair/acceptance gate '+a.stem+' '+str(rt.groups()))
  if 'tilt' in arm and (int(org[1])!=120 or int(org[2])!=120):raise RuntimeError('gravity gate '+a.stem+' '+str(org.groups()))
  if arm.endswith('rotation'):
   ages=list(map(int,orc[4].split()))
   if int(org[3])!=119 or int(org[4])!=119 or int(orc[3]) or ages[10]!=119 or sum(ages)!=119:raise RuntimeError('rotation exact pair gate '+a.stem+' '+str(org.groups())+' '+str(orc.groups()))
  row['diagnostics']={'rt_missing_attempted_accepted_bad':list(map(int,rt.groups())),'gravity_attempted_accepted':list(map(int,org.groups()[:2])),'rotation_attempted_accepted':list(map(int,org.groups()[2:])),'rotation_missing':int(orc[3]),'rotation_age_histogram':list(map(int,orc[4].split())),'pair_count':len(events),'skip_count':len(skips),'pair_digest':hashlib.sha256(json.dumps(events).encode()).hexdigest()}
  return row

def main():
 lock=(HERE/'RUNNING').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 status={'status':'running','started_unix':time.time(),'pid':os.getpid(),'scope':'48 existing public VAL only; local GT oracle diagnostic; no GT position injected','protocol':{'clone_policy':'AN_ACE=0 CLONE_EVERY=10 MAX_CLONES=8 for every arm','translation':'exact GT body-relative displacement at (k-10,k), k=10..1190, 20Hz; sigma 0.002 m, no added noise','tilt':'GT gravity vector every 10 frames k=0..1190; sigma 0.02 in gravity measurement units; no added noise','rotation':'GT relative rotation at same pairs; sigma 0.002 rad; no added noise','scoring':'unaligned camera position RMSE, per-flight; world z vertical; equal-flight aggregation','workers':4},'cohorts':{}}
 st=HERE/'status.json';atomic(st,status)
 try:
  cp=subprocess.run(['/data/backups/rganapa/Sebastian/venv-teacher/bin/python',str(ROOT/'research/stage1_20261128/storage/capacity_gate.py'),'check'],capture_output=True,text=True,timeout=30)
  if cp.returncode:raise RuntimeError('capacity gate failed '+cp.stdout+cp.stderr)
  status['capacity_gate']=cp.stdout.strip();arms,build=prepare();status['builds']={n:{'path':p,'sha256':sha(p)} for n,p in arms.items()};status['rotation_build']=build;atomic(st,status)
  cohorts={c:sorted((STRONG/'pools'/c).glob('*.zip')) for c in ('screen','confirm')}
  if any(len(x)!=24 for x in cohorts.values()) or set(a.stem for a in cohorts['screen'])&set(a.stem for a in cohorts['confirm']):raise RuntimeError('cohort sizes/disjointness failed')
  for c,archives in cohorts.items():
   manifest=json.loads((STRONG/(c+'_manifest.json')).read_text())
   if {x['id'] for x in manifest}!={x.stem for x in archives}:raise RuntimeError('manifest mismatch '+c)
   status['cohorts'][c]={'ids':[x.stem for x in archives],'arms':{}};atomic(st,status)
   for arm,wasm in arms.items():
    folder=HERE/'runs'/c/arm;folder.mkdir(parents=True,exist_ok=True);sp=folder/'scores.json';lookup={}
    if sp.exists():lookup={r['episode']:r for r in json.loads(sp.read_text())['rows'] if not r.get('error')}
    # Warm each module in a private cache before concurrent evaluator processes.
    cache=HERE/'cache'/sha(wasm);cache.mkdir(parents=True,exist_ok=True);os.environ['XDG_CACHE_HOME']=str(cache);os.environ['VIOBENCH_COMPILE_LOCK']=str(cache/'compile.lock')
    if len(lookup)<24:
     with (folder/'warm.log').open('a') as f:subprocess.run([EVAL,'-c','from pathlib import Path; import sys; from viobench.tools.runner.engine import Engine; Engine().module(Path(sys.argv[1]).read_bytes())',wasm],env=os.environ,stdout=f,stderr=subprocess.STDOUT,timeout=900,check=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
     futures={ex.submit(one,a,wasm,folder,arm):a for a in archives if a.stem not in lookup}
     for fut in as_completed(futures):
      a=futures[fut]
      try:lookup[a.stem]=fut.result()
      except Exception as e:lookup[a.stem]={'episode':a.stem,'error':repr(e)}
      atomic(sp,{'rows':list(lookup.values())});status['cohorts'][c]['arms'][arm]={'completed':sum('error' not in x for x in lookup.values()),'errors':[x for x in lookup.values() if 'error' in x], 'scores':str(sp)};atomic(st,status)
    errors=[r for r in lookup.values() if r.get('error')]
    if errors:raise RuntimeError(f'{c}/{arm}: {len(errors)} flight failures: {errors}')
    rows=[lookup[a.stem] for a in archives];scenes={}
    for r in rows:scenes.setdefault(r['scene'],[]).append(r)
    def summary(rr):return {'n':len(rr),**{k:sum(x[k] for x in rr)/len(rr) for k in ('ate_full','horizontal_rmse_m','vertical_rmse_m')}}
    status['cohorts'][c]['arms'][arm].update(summary=summary(rows),per_scene={s:summary(rs) for s,rs in sorted(scenes.items())});atomic(st,status)
  status['status']='complete';status['finished_unix']=time.time();atomic(st,status)
 except BaseException as e:
  status.update(status='failed',error=repr(e),traceback=traceback.format_exc());atomic(st,status);raise
if __name__=='__main__':main()
