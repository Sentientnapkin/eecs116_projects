import json,os,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent; G=Path('/data/backups/rganapa/Sebastian/gen3')
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects')
from research.single_model import run_variant as RV
SRC=G/'research/round4_20261127/strong/screen_manifest.json'
BASE=G/'agents/anchors/builds/snace6e1/solution.wasm'
VAR=ROOT/'builds/s1cnn_A2_L2/solution.wasm'
def atomic(obj):
 p=ROOT/'status.json';t=p.with_suffix('.json.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)
def pool(rows,name):
 d=ROOT/'pools'/name;d.mkdir(parents=True,exist_ok=True)
 for x in d.iterdir():
  if x.is_symlink() or x.is_file(): x.unlink()
 for row in rows: (d/Path(row['source']).name).symlink_to(Path(row['source']).resolve())
 return d
def score(wasm,pooldir,out,name):
 p=RV.run_guest_fast(wasm,pooldir,out,workers=2,name=name);d=json.loads(Path(p).read_text());rows=d['rows']
 if len(rows)!=len(list(pooldir.glob('*.zip'))) or any(r.get('error') or r.get('ate_full') is None for r in rows): raise RuntimeError(f'incomplete/failed {name}: {len(rows)} rows at {p}')
 return p,rows
st=json.loads((ROOT/'status.json').read_text()); st.update(status='pilot_running');atomic(st)
allrows=json.loads(SRC.read_text()); pilot=[next(x for x in allrows if x['cls']==c) for c in ('forest','room','warehouse')]
pd=pool(pilot,'pilot')
bp,br=score(BASE,pd,ROOT/'evals/pilot','baseline')
st['pilot_baseline']={'score':str(bp),'n':len(br),'ate':{r['episode']:r['ate_full'] for r in br}};atomic(st)
vp,vr=score(VAR,pd,ROOT/'evals/pilot','A2_L2')
st['pilot_variant']={'score':str(vp),'n':len(vr),'ate':{r['episode']:r['ate_full'] for r in vr}};st['pilot_complete']=True;st['pilot_passed']=len(vr)==3;atomic(st)
if not st['pilot_passed']:
 st['status']='pilot_failed';atomic(st);raise SystemExit('pilot gate failed; stopped before 24-screen')
st['status']='screen_running';atomic(st)
sd=pool(allrows,'screen')
bp,br=score(BASE,sd,ROOT/'evals/screen','baseline')
st['screen_baseline']={'score':str(bp),'n':len(br),'mean_ate_full':sum(r['ate_full'] for r in br)/len(br)};atomic(st)
vp,vr=score(VAR,sd,ROOT/'evals/screen','A2_L2')
st['screen_variant']={'score':str(vp),'n':len(vr),'mean_ate_full':sum(r['ate_full'] for r in vr)/len(vr),'mean_delta':sum(v['ate_full']-b['ate_full'] for b,v in zip(sorted(br,key=lambda x:x['episode']),sorted(vr,key=lambda x:x['episode'])))/len(vr)}
st['status']='complete';atomic(st)
