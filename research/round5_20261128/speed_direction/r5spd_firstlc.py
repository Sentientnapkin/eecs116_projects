#!/usr/bin/env python3
"""One-factor direction startup gate: enable GT direction only after native LC fusion."""
import fcntl, hashlib, json, os, re, shutil, subprocess, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
EECS=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); G=Path('/data/backups/rganapa/Sebastian/gen3')
R=G/'research/round5_20261128/speed_direction_firstlc'; R4=G/'research/round4_20261127/strong'; R5=G/'research/round5_20261128/speed_direction'; I3=G/'research/i3'
ANCHOR=G/'agents/anchors/builds/snace6e1/solution.wasm'; SRC=R5/'r5spd_oracle.c'; MK=I3/'tools/mk.py'
PY='/data/backups/rganapa/Sebastian/venv-teacher/bin/python'; EVALPY='/data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python'
EXPECTED='1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'
BASE='PRIOR_MODE=1 START_STD=2.0 SPEED_STD=1.0 AB_ZUPT=0 ITER_UPD=1 INV_LAT=0 INV_VZ=0 EDGE=0 SN=1 NS_GCOST=1 MAX_CLONES=8 MAX_OBS=10 AN_ACE=1 AN_DTH=4.0 AN_CEF=6 EDGE=1 EDGE_MYTH=10.0'
DEFS='OR=1 OR_VEL=0.002 OR_VEL_EV=10 OR_VEL_ON=1 OR_VEL_MODE=2 OR_NK=0 OR_VEL_AFTER_LC=1'
PILOT=['s3v3va-ro-9300005','s3v3va-wa-9300329','s3v3va-fo-9300477']
ENV=os.environ.copy(); ENV.update(VIOBENCH_SRC='/dev/shm/sebastian-vio/viobench',VIOBENCH_PNG_CACHE='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(EECS)); from research import wasm_eval

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+f'.{os.getpid()}.{threading.get_ident()}.tmp'); t.write_text(json.dumps(x,indent=2)+'\n'); t.replace(p)
def build(name,defs,source):
 wasm=I3/'builds'/name/'solution.wasm'
 if not wasm.exists():
  with (R/(name+'_build.log')).open('a') as f: subprocess.run([PY,str(MK),name,BASE+' '+defs,str(source)],cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=1800,check=True)
 return wasm
def score(wasm,cohort,name,archives):
 wasm=Path(wasm).resolve(); d=sha(wasm); folder=R/'runs'/cohort/(name+'-'+d[:8]); folder.mkdir(parents=True,exist_ok=True)
 shared=Path('/dev/shm/sebastian-vio/guard-cache')/d; shared.mkdir(parents=True,exist_ok=True)
 ENV.update(PYTHONPATH=str(wasm_eval.SRC),XDG_CACHE_HOME=str(shared),VIOBENCH_COMPILE_LOCK=str(shared/'compile.lock'))
 atomic(folder/'guest.json',{'name':name,'wasm':str(wasm),'sha256':d,'archives':[str(a) for a in archives],'evaluator_src':str(wasm_eval.SRC),'video':False})
 sp=folder/'scores.json'; found={}
 if sp.exists():
  try: found={r['episode']:r for r in json.loads(sp.read_text())['rows'] if r.get('ate_full') is not None and not r.get('error')}
  except Exception: pass
 if any(a.stem not in found for a in archives):
  with (folder/'cache-warm.log').open('a') as f: subprocess.run([EVALPY,'-c','from pathlib import Path; import sys; from viobench.tools.runner.engine import Engine; Engine().module(Path(sys.argv[1]).read_bytes())',str(wasm)],cwd=R,env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=900,check=True)
 def one(a):
  w=folder/a.stem; w.mkdir(parents=True,exist_ok=True)
  with (w/'run.lock').open('a') as lk:
   fcntl.flock(lk,fcntl.LOCK_EX)
   if a.stem in found:return found[a.stem]
   if not (w/'report/report.json').exists():
    with (w/'evaluate.log').open('w') as f: cp=subprocess.run([EVALPY,'-B',str(EECS/'research/single_model/evalmain.py'),'evaluate',str(wasm),str(a)],cwd=w,env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=900,check=False)
    made=w/('report-'+wasm.stem)
    if made.exists():
     if (w/'report').exists():shutil.rmtree(w/'report')
     made.rename(w/'report')
    if cp.returncode:return {'episode':a.stem,'error':f'eval rc={cp.returncode}'}
   try:return wasm_eval.score_one(a,w)
   except Exception as e:return {'episode':a.stem,'error':repr(e)}
 lookup=dict(found)
 with ThreadPoolExecutor(max_workers=2) as ex:
  fut={ex.submit(one,a):a for a in archives if a.stem not in lookup}
  for f in as_completed(fut):
   row=f.result(); lookup[row.get('episode',fut[f].stem)]=row; atomic(sp,{'guest':{'name':name,'wasm':str(wasm),'sha256':d},'rows':[lookup.get(a.stem,{'episode':a.stem,'error':'pending'}) for a in archives]})
 rows=[lookup.get(a.stem,{'episode':a.stem,'error':'pending'}) for a in archives]; atomic(sp,{'guest':{'name':name,'wasm':str(wasm),'sha256':d},'rows':rows})
 if len(rows)!=len(archives) or any(r.get('ate_full') is None or r.get('error') or r.get('failure') or r.get('filled_full',0)>0 for r in rows):raise RuntimeError(f'incomplete/failure/fill {name}/{cohort}: {sp}')
 return rows,sp
def scores(cohort,name):
 p=next((R4/'runs'/cohort).glob(name+'-*/scores.json')); return json.loads(p.read_text())['rows'],p
def summary(cohort,rows,base):
 b={r['episode']:r for r in base}; manifest='screen' if cohort=='pilot' else cohort; tags={x['id']:x['cls'] for x in json.loads((R4/f'{manifest}_manifest.json').read_text())}; ds={r['episode']:r['ate_full']-b[r['episode']]['ate_full'] for r in rows}; scenes={}
 for r in rows:scenes.setdefault(r['scene'],[]).append(ds[r['episode']])
 cls={c:{'n':sum(tags[r['episode']]==c for r in rows),'mean_ate':sum(r['ate_full'] for r in rows if tags[r['episode']]==c)/sum(tags[x['episode']]==c for x in rows),'mean_delta':sum(ds[r['episode']] for r in rows if tags[r['episode']]==c)/sum(tags[x['episode']]==c for x in rows)} for c in ('room','warehouse','forest')}
 return {'n':len(rows),'mean_ate':sum(r['ate_full'] for r in rows)/len(rows),'mean_delta_vs_anchor':sum(ds.values())/len(ds),'max_wasm_peak_fuel':max(r['peak_fuel_per_frame'] for r in rows),'classes':cls,'per_scene_delta':{s:sum(v)/len(v) for s,v in sorted(scenes.items())},'perflight_delta':ds}
def main():
 lock=R/'RUNNING'; sp=R/'status.json'; R.mkdir(parents=True,exist_ok=True)
 if lock.exists():raise RuntimeError('runner lock exists')
 lock.write_text(f'pid={os.getpid()} started={time.time()}\n'); st={'pid':os.getpid(),'status':'running','started':time.time(),'pilot':{},'screen':{},'confirm':{}}; atomic(sp,st)
 try:
  # Copy and modify only the R5 oracle port. Mode 2 behavior waits for the existing native LC K5 update.
  z=SRC.read_text(); z=z.replace('#ifndef OR_VEL_MODE\n#define OR_VEL_MODE 0\n#endif','#ifndef OR_VEL_MODE\n#define OR_VEL_MODE 0\n#endif\n#ifndef OR_VEL_AFTER_LC\n#define OR_VEL_AFTER_LC 0\n#endif')
  z=z.replace('static long or_vlook, or_vtry, or_vok, or_vskip_gt, or_vskip_est;','static long or_vlook, or_vtry, or_vok, or_vskip_gt, or_vskip_est, or_vdefer, or_lc_persist_after_reset; static int or_lc_seen, or_lc_first_k, or_dir_first_k;')
  z=z.replace('or_vok=or_vskip_gt=or_vskip_est=or_gtry=','or_vok=or_vskip_gt=or_vskip_est=or_vdefer=or_lc_persist_after_reset=or_gtry=')
  z=z.replace('memset(or_s, 0, sizeof or_s); or_cnt = 0; memset(or_tri_h, 0, sizeof or_tri_h);', 'memset(or_s, 0, sizeof or_s); or_cnt = 0; memset(or_tri_h, 0, sizeof or_tri_h); or_lc_seen=0; or_lc_first_k=or_dir_first_k=-1;')
  z=z.replace('static void or_step(void) {\n    if (or_i < 0) return;\n    int k = or_k;', 'static void or_step(void) {\n    if (or_i < 0) return;\n    if (lc_applied && !or_lc_seen) { or_lc_seen=1; or_lc_first_k=or_k; }\n    if (or_lc_seen && !lc_applied) or_lc_persist_after_reset++;\n    int k = or_k;')
  z=z.replace('if (or_sched(k, OR_VEL_EV, OR_VEL_T0, OR_VEL_T1) && k - OR_VEL_LAT >= 0) {','if (OR_VEL_AFTER_LC && or_sched(k, OR_VEL_EV, OR_VEL_T0, OR_VEL_T1) && k - OR_VEL_LAT >= 0 && !or_lc_seen) or_vdefer++;\n    if (or_sched(k, OR_VEL_EV, OR_VEL_T0, OR_VEL_T1) && k - OR_VEL_LAT >= 0 && (!OR_VEL_AFTER_LC || or_lc_seen)) {')
  z=z.replace('or_vtry++; or_vok += or_upd(r, 3, OR_VEL);\n        } else { if (sb <= 0.3)', 'or_vtry++; if (or_dir_first_k < 0) or_dir_first_k=k; or_vok += or_upd(r, 3, OR_VEL);\n        } else { if (sb <= 0.3)')
  z=z.replace('SKIP_EST %ld\\n", or_i, or_vlook, or_vtry, or_vok, or_vskip_gt, or_vskip_est','SKIP_EST %ld DEFER %ld\\n", or_i, or_vlook, or_vtry, or_vok, or_vskip_gt, or_vskip_est, or_vdefer')
  z=z.replace('fprintf(stderr, "ORG %ld %ld %.9g ORR %ld %ld %.9g\\n",or_gtry,or_gok,or_gres,or_rtry,or_rok,or_rres);','fprintf(stderr, "ORG %ld %ld %.9g ORR %ld %ld %.9g\\n",or_gtry,or_gok,or_gres,or_rtry,or_rok,or_rres); fprintf(stderr, "ORL %d %ld %ld %ld\\n",or_lc_seen,or_lc_first_k,or_dir_first_k,or_lc_persist_after_reset);')
  source=R/'r5spd_firstlc_oracle.c'; source.write_text(z)
  for needle in ('or_lc_seen=0','or_lc_first_k=or_dir_first_k=-1','if (lc_applied && !or_lc_seen)','!OR_VEL_AFTER_LC || or_lc_seen','ORL %d','DEFER %ld'):
   if needle not in z:raise RuntimeError('one-shot latch instrumentation missing '+needle)
  if sha(ANCHOR)!=EXPECTED:raise RuntimeError('anchor hash changed')
  gate=build('r5spd_firstlc_or0_gate','OR=0',source)
  if sha(gate)!=EXPECTED:raise RuntimeError('OR=0 byte identity failed')
  st['or0_hash_gate']=sha(gate); atomic(sp,st)
  # Build selected episode paths without copying any input archive.
  byid={p.stem:p for p in (R4/'pools/screen').glob('*.zip')}; pa=[byid[e] for e in PILOT]
  control=build('r5spd_firstlc_control','OR=1',source); anchor={r['episode']:r for r in scores('screen','r4_strong_anchor')[0]}
  crows,cpath=score(control,'pilot','r5spd_firstlc_control',pa)
  if any(anchor[r['episode']]['ate_full']!=r['ate_full'] for r in crows):raise RuntimeError('pilot OR=1-off identity failed')
  st['pilot']['identity_gate']='OR=0 hash + OR=1-off exact anchor ATE 3/3'; st['pilot']['control_score_path']=str(cpath); atomic(sp,st)
  wasm=build('r5spd_direction_firstlc',DEFS,source); rows,p=score(wasm,'pilot','r5spd_direction_firstlc',pa)
  base=[anchor[r['episode']] for r in rows]; ung={r['episode']:r for r in json.loads(next((R5/'runs/screen').glob('r5spd_direction-*/scores.json')).read_text())['rows']}; sm=summary('pilot',rows,base)
  per={r['episode']:{'ate':r['ate_full'],'delta_anchor':r['ate_full']-anchor[r['episode']]['ate_full'],'delta_ungated':r['ate_full']-ung[r['episode']]['ate_full']} for r in rows}
  cnt=[]
  for r in rows:
   folder=R/'runs/pilot'/(f'r5spd_direction_firstlc-{sha(wasm)[:8]}')/r['episode']/'report/logs'
   txt='\n'.join(q.read_text(errors='replace') for q in folder.glob('*/stderr.txt'))
   m=re.search(r'ORV\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+SKIP_GT\s+(\d+)\s+SKIP_EST\s+(\d+)\s+DEFER\s+(\d+)',txt)
   if not m:raise RuntimeError(f'missing ORV/DEFER counters {r["episode"]}')
   cnt.append({'episode':r['episode'],'attempted':int(m[3]),'accepted':int(m[4]),'low_speed_gt_skips':int(m[5]),'low_speed_est_skips':int(m[6]),'deferred_until_first_lc_fusion':int(m[7]),'first_lc_applied_k':int(re.search(r'ORL\s+\d+\s+(-?\d+)\s+(-?\d+)\s+\d+',txt)[1]),'first_gt_direction_k':int(re.search(r'ORL\s+\d+\s+-?\d+\s+(-?\d+)\s+\d+',txt)[1]),'frames_after_lc_reanchor_reset_while_latched':int(re.search(r'ORL\s+\d+\s+-?\d+\s+-?\d+\s+(\d+)',txt)[1])})
  st['pilot'].update(score_path=str(p),wasm_sha256=sha(wasm),summary=sm,perflight=per,oracle_counters=cnt); atomic(sp,st)
  # Viability gate: ≥2/3 improve vs ungated direction, all three within +0.5m of anchor.
  if sum(v['delta_ungated']<0 for v in per.values())<2 or max(v['delta_anchor'] for v in per.values())>0.5:
   st['status']='pilot_no_improvement'; st['finished']=time.time(); atomic(sp,st); return
  cohort='screen'
  rows,p=score(wasm,cohort,'r5spd_direction_firstlc',sorted((R4/'pools'/cohort).glob('*.zip'))); base=scores(cohort,'r4_strong_anchor')[0]
  st[cohort]={'score_path':str(p),'wasm_sha256':sha(wasm),'summary':summary(cohort,rows,base)}; atomic(sp,st)
  x=st['screen']['summary']; promote=x['mean_delta_vs_anchor']<=-0.02 and max(q['mean_delta'] for q in x['classes'].values())<=0.02
  st['promote_confirm']=promote; atomic(sp,st)
  if promote:
   rows,p=score(wasm,'confirm','r5spd_direction_firstlc',sorted((R4/'pools/confirm').glob('*.zip'))); base=scores('confirm','r4_strong_anchor')[0]
   st['confirm']={'score_path':str(p),'wasm_sha256':sha(wasm),'summary':summary('confirm',rows,base)}; atomic(sp,st)
  st['status']='complete'; st['finished']=time.time(); atomic(sp,st)
 except BaseException as e:
  st['status']='failed';st['error']=repr(e);st['traceback']=traceback.format_exc();st['failed_at']=time.time();atomic(sp,st);raise
 finally:lock.unlink(missing_ok=True)
if __name__=='__main__':main()
