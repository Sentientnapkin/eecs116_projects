#!/usr/bin/env python3
"""Replay production clone policy with translation off; emit per-exposure clone IDs/times."""
import argparse,json,re,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent; ROOT=H.parents[3]; SEB=ROOT.parent
ap=argparse.ArgumentParser();ap.add_argument('--flight',required=True);a=ap.parse_args()
w=H/'runs'/a.flight;w.mkdir(parents=True,exist_ok=True)
subprocess.run([sys.executable,str(ROOT/'research/translation_epoch74_vsc/fusion/build.py'),str(w/'src'),'--base','snace_vsc'],check=True,stdout=subprocess.DEVNULL)
p=w/'src/solution.c';s=p.read_text();s=s.replace('#include "bridge.h"','#include "bridge.h"\nstatic int sched_frame;')
s=s.replace('    dt_frame_time = t;','    dt_frame_time = t;\n    if (!initialized) sched_frame=0; else sched_frame++;')
s=s.replace('        add_clone();\n#if VIS4','        add_clone();\n        fprintf(stderr,"SCHED_INIT %d %.17g %d %.17g\\n",sched_frame,t,clones[nclones-1].id,clones[nclones-1].dt_time);\n#if VIS4')
s=s.replace('    dt_apply(t);\n    vision(frame);','    fprintf(stderr,"SCHED_PRE %d %.17g",sched_frame,t); for(int q=0;q<nclones;q++) fprintf(stderr," %d:%.17g",clones[q].id,clones[q].dt_time); fprintf(stderr,"\\n");\n    dt_apply(t);\n    vision(frame);\n    fprintf(stderr,"SCHED_POST %d %.17g",sched_frame,t); for(int q=0;q<nclones;q++) fprintf(stderr," %d:%.17g",clones[q].id,clones[q].dt_time); fprintf(stderr,"\\n");')
p.write_text(s)
pool=w/'pool';pool.mkdir(exist_ok=True);ep=SEB/'gen3/out/keep'/f'{a.flight}.zip';assert ep.is_file();link=pool/ep.name
if not link.exists():link.symlink_to(ep)
b=w/'build';cmd=['cmake','-S',str(w/'src'),'-B',str(b),f'-DCMAKE_TOOLCHAIN_FILE={SEB}/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake','-DVIOBENCH_NATIVE_DIR=/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native']
for c in [cmd,['cmake','--build',str(b),'--parallel','1']]:subprocess.run(c,check=True,stdout=subprocess.DEVNULL,timeout=900)
sys.path.insert(0,str(ROOT));from research.single_model.run_variant import run_guest_fast
score=run_guest_fast(b/'solution.wasm',pool,w/'scores',workers=1,name='off');row=json.loads(score.read_text())['rows'][0];assert row.get('completed') and not row.get('failure') and not row.get('filled_full',0),row
log=next((score.parent/a.flight/'report/logs').glob('*/stderr.txt')).read_text(); rows={}
for typ,frame,t,tail in re.findall(r'^SCHED_(PRE|POST) (\d+) ([^ ]+) ?(.*)$',log,re.M):
 f=int(frame);r=rows.setdefault(f,{'frame':f,'time_s':float(t)});r[typ.lower()]=[{'id':int(x.split(':')[0]),'time_s':float(x.split(':')[1])} for x in tail.split()]
init=re.search(r'^SCHED_INIT (\d+) ([^ ]+) (\d+) ([^ ]+)$',log,re.M);assert init
rows[0]={'frame':0,'time_s':float(init[2]),'post':[{'id':int(init[3]),'time_s':float(init[4])}],'pre':[]}
assert len(rows)==1200 and all('pre' in x and 'post' in x for x in rows.values()),len(rows)
prev=set();events=[]
for f,r in sorted(rows.items()):
 for c in r['post']:
  if c['id'] not in prev: events.append({'anchor_frame':f,'anchor_time_s':c['time_s'],'clone_id':c['id'],'endpoint_frame':f+5})
 prev={x['id'] for x in r['post']}
last=-1
for e in events:
 f=e['endpoint_frame'];e['nonoverlap_selected']=e['anchor_frame']>=last and f<1200
 if e['nonoverlap_selected']:
  last=f;e['retained_pre_vision']=any(c['id']==e['clone_id'] and c['time_s']==e['anchor_time_s'] for c in rows[f]['pre'])
out={'flight':a.flight,'ate_full_m':row['ate_full'],'frame_rows':[rows[i] for i in sorted(rows)],'clone_events':events};(H/f'{a.flight}_clone_events.json').write_text(json.dumps(out,indent=2)+'\n');print(a.flight,len(events),sum(x['nonoverlap_selected'] for x in events),sum(x.get('retained_pre_vision',False) for x in events),flush=True)
