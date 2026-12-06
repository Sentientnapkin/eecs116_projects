#!/usr/bin/env python3
"""A160ft pilot then bounded 24-flight Stage 1 screen, with atomic receipts."""
import hashlib, json, os, sys, time
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
F=ROOT/'research/stage1_20261128/large_velocity'
G=Path('/data/backups/rganapa/Sebastian/gen3')
sys.path.insert(0,str(ROOT))
from research.single_model import run_variant as RV
MAN=G/'research/round4_20261127/strong/screen_manifest.json'
BASE=G/'agents/anchors/builds/snace6e1/solution.wasm'
ARMS={'A160ft_period1':F/'builds/a160ft_p1/solution.wasm',
      'A160ft_period10':F/'builds/a160ft_p10/solution.wasm'}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(obj):
    p=F/'status.json'; q=p.with_suffix('.json.tmp'); q.write_text(json.dumps(obj,indent=2)+'\n'); q.replace(p)
def pool(rows,name):
    d=F/'pools'/name; d.mkdir(parents=True,exist_ok=True)
    for x in d.iterdir():
        if x.is_symlink() or x.is_file(): x.unlink()
    for row in rows: (d/Path(row['source']).name).symlink_to(Path(row['source']).resolve())
    return d
def score(wasm, rows, name):
    pd=pool(rows,name)
    out=F/'evals'/name
    p=RV.run_guest_fast(wasm,pd,out,workers=2,name=name)
    d=json.loads(Path(p).read_text()); got=d.get('rows',[])
    if len(got)!=len(rows) or any(r.get('error') or r.get('ate_full') is None for r in got):
        raise RuntimeError(f'incomplete eval {name}: {len(got)}/{len(rows)} at {p}')
    logs={}
    folder=Path(p).parent
    for row in got:
        stderr=next(iter((folder/row['episode']/'report'/'logs').glob('*/stderr.txt')),None)
        logs[row['episode']]=stderr.read_text(errors='replace') if stderr else ''
    complete_counts={ep:txt.count('LARGE event=complete') for ep,txt in logs.items()}
    launch_counts={ep:txt.count('LARGE event=launch') for ep,txt in logs.items()}
    return {'scores':str(p),'n':len(got),'mean_ate':sum(r['ate_full'] for r in got)/len(got),
            'ate':{r['episode']:r['ate_full'] for r in got},
            'peak_fuel_per_frame':max((r.get('peak_fuel_per_frame',0) or 0) for r in got),
            'window_launches':launch_counts,'window_completions':complete_counts,
            'logs':{ep:str(folder/ep/'evaluate.log') for ep in logs},'rows':got}

manifest=json.loads(MAN.read_text()); assert len(manifest)==24
for p in [BASE,*ARMS.values(),MAN]: assert p.is_file(),p
st={'status':'preflight_ok','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
    'baseline_sha256':sha(BASE),'large_model_source':str(G/'agents/netv2/src/A160ft.c'),
    'large_checkpoint_sha256':sha(G/'agents/netv2/runs/A160ft/best.pt'),
    'arm_sha256':{k:sha(v) for k,v in ARMS.items()},'screen_manifest_sha256':sha(MAN),
    'protocol':{'pilot':'one episode per class','screen':'24 frozen episodes after all pilot outputs complete',
                'workers_max':2,'main':'A160ft every frame at K=5','matched_control':'same model every 10 frames',
                'ground_truth_inputs':False,'training':False,'fuel_governor_bypass':'GOV_FREE_DET=1; measured evaluator fuel is reported'} }
atomic(st)
try:
    pilot=[next(x for x in manifest if x['cls']==c) for c in ('forest','room','warehouse')]
    st['status']='pilot_running'; atomic(st)
    b=score(BASE,pilot,'pilot_baseline'); st['pilot_baseline']={k:v for k,v in b.items() if k!='rows'}; atomic(st)
    pilot_ok=True
    for arm,wasm in ARMS.items():
        r=score(wasm,pilot,'pilot_'+arm); st['pilot_'+arm]={k:v for k,v in r.items() if k!='rows'}; atomic(st)
        # Require a real synchronous measurement application on each pilot
        # episode and retain the event logs with physical stream timestamps.
        pilot_ok &= all(v>0 for v in r['window_completions'].values())
    if not pilot_ok: raise RuntimeError('pilot outputs incomplete or no applied frequency update; 24-screen stopped')
    st['pilot_complete']=True; st['status']='screen_running'; atomic(st)
    for arm,wasm in ARMS.items():
        r=score(wasm,manifest,'screen_'+arm); st['screen_'+arm]={k:v for k,v in r.items() if k!='rows'}; atomic(st)
    st['status']='complete'
except Exception as e:
    st['status']='failed'; st['error']=repr(e)
    raise
finally: atomic(st)
