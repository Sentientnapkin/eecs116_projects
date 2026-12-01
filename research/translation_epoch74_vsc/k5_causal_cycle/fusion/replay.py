#!/usr/bin/env python3
"""Actual-clone K5 diagnostic replay, adaptive closed loop, frozen calibration."""
import argparse, hashlib, importlib.util, json, re, subprocess, sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; ROOT=H.parents[3]; SEB=ROOT.parent
ap=argparse.ArgumentParser(); ap.add_argument('--flight',default='s3v3va-wa-9300313'); ap.add_argument('--placement',choices=['pre','post','post_a2'],default='post'); ap.add_argument('--seeds',default='741,742,743,744,745,746,747,748'); a=ap.parse_args()
d=json.loads((ROOT/'research/translation_epoch74_vsc/k5_cycle/schedule'/f'{a.flight}_dense.json').read_text()); rows=d['rows']; assert len(rows)==1195
spec=importlib.util.spec_from_file_location('cal',ROOT/'research/translation_epoch74_vsc/k5_cycle/perturbations/run.py'); cal=importlib.util.module_from_spec(spec);spec.loader.exec_module(cal);cov,rho,n=cal.calibration();L=np.linalg.cholesky(cov)
w=H/'runs'/f'{a.flight}-{a.placement}';w.mkdir(parents=True,exist_ok=True)
subprocess.run([sys.executable,str(ROOT/'research/translation_epoch74_vsc/fusion/build.py'),str(w/'src'),'--base','snace_vsc'],check=True,stdout=subprocess.DEVNULL)
p=w/'src/solution.c';s=p.read_text().replace('#include "bridge.h"','#include "bridge.h"\n#include "pairs.h"').replace('    dt_frame_time = t;','    dt_frame_time = t;\n    if (!initialized) { sf=0; last_end=0; memset(due,0,sizeof due); } else sf++;').replace('        add_clone();\n#if VIS4','        add_clone();\n        due[5]=1; last_end=5;\n#if VIS4')
hook='''    if(sf<1200 && due[sf]) { const Pair *z=&pairs[sf-5]; int match=0,idx=-1;
      for(int c=0;c<nclones;c++) if(clones[c].dt_time==z->ta) {match++;idx=c;}
      if(fabs(t-z->tb)>1e-9) fprintf(stderr,"BAD_TIME %d\\n",sf);
      int status; if(ARM==0) status=match==1?6:4; else {double v[3];
        for(int j=0;j<3;j++) v[j]=ARM==1?z->gt[j]:(ARM==2?z->pred[j]:z->noisy[j]);
        if(ARM>=4 && match==1) {double wd[3],est[3]; for(int j=0;j<3;j++) wd[j]=pos[j]-clones[idx].p[j]; m3tvec(clones[idx].R,wd,est);
          double norm=0; for(int j=0;j<3;j++) norm+=(z->pred[j]-est[j])*(z->pred[j]-est[j]); norm=sqrt(norm);
          for(int j=0;j<3;j++) v[j]=est[j]+(ARM==4?0:(ARM==5?est[j]-z->pred[j]:norm*z->unit[j])); }
        if(dt_queue(z->ta,t,v[0],v[1],v[2],0.0064,11.345)) {dt_apply(t);status=dt_status();} else status=7;}
      fprintf(stderr,"EVENT %d %d %d %d\\n",sf,sf-5,idx,status);
    }
'''
sched='''    if(sf+5<1200 && sf>=last_end) for(int c=0;c<nclones;c++) if(clones[c].dt_time==t) {due[sf+5]=1;last_end=sf+5;break;}
'''
old='    dt_apply(t);\n    vision(frame);';assert s.count(old)==1
s=s.replace(old, (hook+'    vision(frame);\n'+sched) if a.placement=='pre' else ('    vision(frame);\n'+(hook+sched if a.placement=='post' else '')));
if a.placement=='post_a2':
 marker='    tc_began = 0;\n#if AUD_STATS'; assert s.count(marker)==1; s=s.replace(marker,'    tc_began = 0;\n'+hook+sched+'#if AUD_STATS')
p.write_text(s)
pool=w/'pool';pool.mkdir(exist_ok=True);ep=SEB/'gen3/out/keep'/f'{a.flight}.zip';link=pool/ep.name
if not link.exists():link.symlink_to(ep)
sys.path.insert(0,str(ROOT));from research.single_model.run_variant import run_guest_fast
out={'flight':a.flight,'placement':a.placement,'schedule':'actual newly added clone after vision, next endpoint +5, greedy nonoverlap, exact anchor','variance_m2':0.0064,'gate':11.345,'noise_covariance_m2':cov.tolist(),'ar1_rho':rho,'calibration_pairs':n,'arms':{}}
seeds=list(map(int,a.seeds.split(','))) if a.seeds else [];jobs=[('off',0,None,None),('oracle',1,None,None),('cnn',2,None,None),('zero',4,None,None),('sign',5,None,None)]+[(f'{kind}_{seed}',3 if kind in ('iid','ar1') else 6,kind,seed) for kind in ('iid','ar1','random') for seed in seeds]
for name,arm,kind,seed in jobs:
 rng=np.random.default_rng(seed);state=rng.standard_normal(3);head=['typedef struct {double ta,tb,gt[3],pred[3],noisy[3],unit[3];} Pair;','static const Pair pairs[1195]={']
 for k,r in enumerate(rows):
  if k:state=rng.standard_normal(3) if kind!='ar1' else rho**0.2*state+np.sqrt(1-rho**0.4)*rng.standard_normal(3)
  # indexed by all potential anchor frames: preserve AR(1) correlation at actual K5 event spacing
  gt=np.array(r['interpolated_gt_body_m']);u=rng.standard_normal(3);u/=np.linalg.norm(u)
  vals=[gt,r['prediction_body_m'],gt+L@state,u]
  head.append('{%.17g,%.17g,%s},'%(r['anchor_time_s'],r['endpoint_time_s'],','.join('{'+','.join('%.17g'%x for x in v)+'}' for v in vals)))
 head+=['};','static int sf, due[1200], last_end;'];(w/'src/pairs.h').write_text('\n'.join(head)+'\n')
 b=w/'build';cmd=['cmake','-S',str(w/'src'),'-B',str(b),f'-DCMAKE_TOOLCHAIN_FILE={SEB}/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake','-DVIOBENCH_NATIVE_DIR=/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native',f'-DCMAKE_C_FLAGS=-DARM={arm}']
 for c in [cmd,['cmake','--build',str(b),'--clean-first','--parallel','1']]:subprocess.run(c,check=True,stdout=subprocess.DEVNULL,timeout=900)
 score=run_guest_fast(b/'solution.wasm',pool,w/'scores',workers=1,name=name);row=json.loads(score.read_text())['rows'][0];assert row.get('completed') and not row.get('failure') and not row.get('filled_full',0),row
 log=next((score.parent/a.flight/'report/logs').glob('*/stderr.txt')).read_text();assert 'BAD_TIME' not in log
 ev=[list(map(int,x)) for x in re.findall(r'^EVENT (\d+) (\d+) (-?\d+) (\d+)$',log,re.M)]
 out['arms'][name]={'ate_full_m':row['ate_full'],'events':ev,'counts':{str(k):sum(x[3]==k for x in ev) for k in (2,3,4,5,6,7)},'wasm_sha256':hashlib.sha256((b/'solution.wasm').read_bytes()).hexdigest()};(w/'result.json').write_text(json.dumps(out,indent=2)+'\n');print(name,row['ate_full'],len(ev),out['arms'][name]['counts'],flush=True)
