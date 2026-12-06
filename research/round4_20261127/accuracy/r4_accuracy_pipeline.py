#!/usr/bin/env python3
"""Finite stratified MAX_DEPTH=20 screen and scene-disjoint conditional confirmation."""
import json, zipfile, glob, hashlib, os, subprocess, time
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/round4_20261127/accuracy'); G=Path('/data/backups/rganapa/Sebastian/gen3'); POOL=G/'pools/v3val'
BASE=ROOT/'builds/builds/r4_acc_base/solution.wasm'; PY='/data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python'; EV=Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/wasm_eval.py'); STATUS=ROOT/'status.json'; LOG=ROOT/'logs/r4_accuracy_pipeline.log'
FLAGS='PRIOR_MODE=1 START_STD=2.0 SPEED_STD=1.0 AB_ZUPT=0 ITER_UPD=1 INV_LAT=0 INV_VZ=0 EDGE=1 SN=1 NS_GCOST=1 MAX_CLONES=8 MAX_OBS=10 AN_ACE=1 AN_DTH=4.0 AN_CEF=6 EDGE_MYTH=10.0'
def meta(p):
 with zipfile.ZipFile(p) as z:
  d=json.loads(z.read(next(n for n in z.namelist() if n.endswith('/episode.json')))); m=d['meta']; f=m['flight']; s=m['spawn']; return {'id':p.stem,'cls':f['setting_class'],'scene':s.get('scene') or f['scene'],'ep':f['id']}
def pool(name,rows):
 d=ROOT/'pools'/name; d.mkdir(parents=True,exist_ok=True); (d/'keep.txt').write_text(''.join(x['id']+'\n' for x in rows))
 for x in rows:
  q=d/(x['id']+'.zip')
  if not q.exists(): q.symlink_to(POOL/(x['id']+'.zip'))
 return d
def status(x):
 t=STATUS.with_suffix('.tmp'); t.write_text(json.dumps(x,indent=2)); os.replace(t,STATUS)
def evaluate(name,pooldir):
 out=ROOT/'evals'/(name+'__'+pooldir.name); out.mkdir(parents=True,exist_ok=True); archives=sorted(map(str,pooldir.glob('*.zip')))
 env=os.environ.copy(); env.update(VIOBENCH_SRC='/dev/shm/sebastian-vio/viobench',PYTHONPATH='/data/backups/rganapa/Sebastian/eecs116_projects')
 cmds=[[PY,'-B',str(EV),'run','--wasm',str(ROOT/'builds/builds'/name/'solution.wasm'),'--archives',*archives,'--out',str(out),'--workers','6'],[PY,'-B',str(EV),'score','--out',str(out)]]
 with LOG.open('a') as f:
  for c in cmds:
   f.write('\n## '+time.asctime()+' '+' '.join(c)+'\n'); f.flush(); subprocess.run(c,cwd=G,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=7200)
 rows=[{'id':r['episode'],'ate':r.get('ate_full'),'peak':r.get('peak_fuel_per_frame'),'err':r.get('failure')} for r in json.loads((out/'scores.json').read_text())['rows']]
 if len(rows)!=len(archives) or any(r['ate'] is None for r in rows): raise RuntimeError(f'{name}/{pooldir.name}: failed/missing flights {sum(r["ate"] is None for r in rows)}/{len(archives)}')
 return rows
def main():
 status({'stage':'running','pid':os.getpid(),'started_unix':time.time()})
 assert hashlib.sha256(BASE.read_bytes()).hexdigest()=='1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'
 allr=[meta(Path(p)) for p in glob.glob(str(POOL/'*.zip'))]; screen=[]; confirm=[]
 for cls in ('room','warehouse','forest'):
  rr=sorted([r for r in allr if r['cls']==cls],key=lambda r:hashlib.sha256((r['id']+'r4acc').encode()).hexdigest())
  if cls=='warehouse': screen+=rr[:18]; confirm+=rr[18:36]
  else:
   groups={}
   for r in rr: groups.setdefault(r['scene'],[]).append(r)
   gs=sorted(groups,key=lambda x:hashlib.sha256((x+'r4scene').encode()).hexdigest()); sg=set(gs[::2]); cg=set(gs[1::2])
   screen += [r for r in rr if r['scene'] in sg][:18]; confirm += [r for r in rr if r['scene'] in cg][:18]
 assert not (set(x['ep'] for x in screen)&set(x['ep'] for x in confirm))
 assert all(sum(x['cls']==c for x in screen)>=12 and sum(x['cls']==c for x in confirm)>=12 for c in ('room','warehouse','forest'))
 sp=pool('r4acc_screen',screen); cp=pool('r4acc_confirm',confirm)
 (ROOT/'manifests.json').write_text(json.dumps({'screen':screen,'confirm':confirm,'episode_overlap':0,'screen_scenes':{c:len(set(x['scene'] for x in screen if x['cls']==c)) for c in ('room','warehouse','forest')},'confirm_scenes':{c:len(set(x['scene'] for x in confirm if x['cls']==c)) for c in ('room','warehouse','forest')}},indent=2))
 if not (ROOT/'builds/builds/r4_acc_depth20/solution.wasm').exists():
  src=ROOT/'r4_accuracy_base_sn.c'; patched=ROOT/'r4_accuracy_depth20.c'; patched.write_text(src.read_text().replace('#define MAX_DEPTH 40.0','#define MAX_DEPTH 20.0'))
  subprocess.run([PY.replace('venv-viobench-9b1b079','venv-teacher'),str(ROOT/'r4_accuracy_mk.py'),'r4_acc_depth20',FLAGS,str(patched)],check=True)
 b=evaluate('r4_acc_base',sp); c=evaluate('r4_acc_depth20',sp); bm={x['id']:x for x in b}; cm={x['id']:x for x in c}; ids=sorted(set(bm)&set(cm)); d=sum(cm[x]['ate']-bm[x]['ate'] for x in ids)/len(ids)
 result={'stage':'screen','n':len(ids),'delta':d,'by_class':{k:sum(cm[x]['ate']-bm[x]['ate'] for x in ids if next(y for y in screen if y['id']==x)['cls']==k)/sum(next(y for y in screen if y['id']==x)['cls']==k for x in ids) for k in ('room','warehouse','forest')}}; status(result)
 if d < -0.02:
  b=evaluate('r4_acc_base',cp); c=evaluate('r4_acc_depth20',cp); bm={x['id']:x for x in b}; cm={x['id']:x for x in c}; ids=sorted(set(bm)&set(cm)); dif=[cm[x]['ate']-bm[x]['ate'] for x in ids]; by={x['id']:x for x in confirm}; scenes=sorted(set(by[x]['scene'] for x in ids)); import random
  rng=random.Random(91604); boot=[]
  for _ in range(5000):
   ss=[rng.choice(scenes) for _ in scenes]; vals=[dif[i] for sc in ss for i,x in enumerate(ids) if by[x]['scene']==sc]; boot.append(sum(vals)/len(vals))
  vals=sorted(boot); result={'stage':'confirm','n':len(ids),'delta':sum(dif)/len(dif),'scene_boot_ci95':[vals[125],vals[4874]],'by_class':{k:sum(cm[x]['ate']-bm[x]['ate'] for x in ids if by[x]['cls']==k)/sum(by[x]['cls']==k for x in ids) for k in ('room','warehouse','forest')}}; status(result)
 (ROOT/'DONE').write_text('complete\n')
if __name__=='__main__':
 try: main()
 except BaseException as exc:
  status({'stage':'failed','error':repr(exc),'pid':os.getpid()})
  raise
