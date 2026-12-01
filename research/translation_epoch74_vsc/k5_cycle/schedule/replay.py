#!/usr/bin/env python3
"""Dynamic clone-driven nonoverlapping K5 replay; off, interpolated oracle, learned."""
import argparse,hashlib,json,subprocess,sys,re
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[3];SEB=ROOT.parent
ap=argparse.ArgumentParser();ap.add_argument('--flight',required=True);a=ap.parse_args();data=json.loads((H/f'{a.flight}_dense.json').read_text());rows=data['rows'];assert len(rows)==1195
w=H/'replays'/a.flight;w.mkdir(parents=True,exist_ok=True);subprocess.run([sys.executable,str(ROOT/'research/translation_epoch74_vsc/fusion/build.py'),str(w/'src'),'--base','snace_vsc'],check=True,stdout=subprocess.DEVNULL)
head=['typedef struct {double ta,tb,gt[3],pred[3];} Pair;','static const Pair pairs[1195]={']
for r in rows:head.append('{%.17g,%.17g,{%s},{%s}},'%(r['anchor_time_s'],r['endpoint_time_s'],','.join('%.17g'%v for v in r['interpolated_gt_body_m']),','.join('%.17g'%v for v in r['prediction_body_m'])))
head+=['};','static int sf, due[1200], last_end;','static void consider(int frame, double t) { if (frame+5>=1200 || frame<last_end) return; for(int c=0;c<nclones;c++) if(clones[c].dt_time==t) { due[frame+5]=1; last_end=frame+5; fprintf(stderr,"SCHED_NEW %d %d %.17g\\n",frame,clones[c].id,t); break; } }']
# consider needs clone definitions, so insert just before main hook rather than header
(w/'src/pairs.h').write_text('\n'.join(head[:-1])+'\n')
p=w/'src/solution.c';s=p.read_text().replace('#include "bridge.h"','#include "bridge.h"\n#include "pairs.h"')
s=s.replace('    dt_frame_time = t;','    dt_frame_time = t;\n    if (!initialized) { sf=0; last_end=0; memset(due,0,sizeof due); } else sf++;')
s=s.replace('        add_clone();\n#if VIS4','        add_clone();\n        due[5]=1; last_end=5; fprintf(stderr,"SCHED_NEW 0 %d %.17g\\n",clones[nclones-1].id,t);\n#if VIS4')
hook='''    if(sf<1200 && due[sf]) { const Pair *z=&pairs[sf-5]; int match=0,id=-1;
      for(int c=0;c<nclones;c++) if(clones[c].dt_time==z->ta) {match++;id=clones[c].id;}
      if(fabs(t-z->tb)>1e-9) fprintf(stderr,"BAD_TIME %d\\n",sf);
      int status; if(ARM==0) status=match==1?6:4; else {const double *v=ARM==1?z->gt:z->pred;
       if(dt_queue(z->ta,t,v[0],v[1],v[2],0.0064,11.345)) {dt_apply(t);status=dt_status();} else status=7;}
      fprintf(stderr,"SCHED_EVENT %d %d %d %d\\n",sf,sf-5,id,status);
    }
    dt_apply(t);
    vision(frame);
    if(sf+5<1200 && sf>=last_end) for(int c=0;c<nclones;c++) if(clones[c].dt_time==t) {due[sf+5]=1;last_end=sf+5;fprintf(stderr,"SCHED_NEW %d %d %.17g\\n",sf,clones[c].id,t);break;}
'''
s=s.replace('    dt_apply(t);\n    vision(frame);',hook);p.write_text(s)
pool=w/'pool';pool.mkdir(exist_ok=True);ep=SEB/'gen3/out/keep'/f'{a.flight}.zip';link=pool/ep.name
if not link.exists():link.symlink_to(ep)
sys.path.insert(0,str(ROOT));from research.single_model.run_variant import run_guest_fast
out={'flight':a.flight,'schedule':'new production clone at a; candidate a+5; greedy nonoverlap; exact timestamp; pre-vision','arms':{}}
for name,arm in [('off',0),('oracle',1),('learned',2)]:
 b=w/f'build_{name}';cmd=['cmake','-S',str(w/'src'),'-B',str(b),f'-DCMAKE_TOOLCHAIN_FILE={SEB}/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake','-DVIOBENCH_NATIVE_DIR=/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native',f'-DCMAKE_C_FLAGS=-DARM={arm}']
 for c in [cmd,['cmake','--build',str(b),'--parallel','1']]:subprocess.run(c,check=True,stdout=subprocess.DEVNULL,timeout=900)
 score=run_guest_fast(b/'solution.wasm',pool,w/'scores',workers=1,name=name);row=json.loads(score.read_text())['rows'][0];assert row.get('completed') and not row.get('failure') and not row.get('filled_full',0),row
 log=next((score.parent/a.flight/'report/logs').glob('*/stderr.txt')).read_text();assert 'BAD_TIME' not in log
 ev=[list(map(int,x)) for x in re.findall(r'^SCHED_EVENT (\d+) (\d+) (-?\d+) (\d+)$',log,re.M)];new=[(int(f),int(i),float(t)) for f,i,t in re.findall(r'^SCHED_NEW (\d+) (\d+) ([^ ]+)$',log,re.M)]
 out['arms'][name]={'ate_full_m':row['ate_full'],'events':ev,'selected_clones':new,'counts':{str(k):sum(x[3]==k for x in ev) for k in (2,3,4,5,6,7)},'wasm_sha256':hashlib.sha256((b/'solution.wasm').read_bytes()).hexdigest()};(H/f'{a.flight}_replay.json').write_text(json.dumps(out,indent=2)+'\n');print(a.flight,name,len(ev),out['arms'][name]['counts'],row['ate_full'],flush=True)
