#!/usr/bin/env python3
"""Bounded four-worker fixed-grid epoch74 host-factor development replay."""
import concurrent.futures,hashlib,json,os,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parents[3]; H=Path(__file__).resolve().parent; S=R.parent
sys.path.insert(0,str(R));from research.single_model.run_variant import run_guest_fast

def one(f,rows):
 w=H/'factor_runs'/f;w.mkdir(parents=True,exist_ok=True); result=w/'result.json'
 if result.exists(): return json.loads(result.read_text())
 start=time.time();src=w/'src';subprocess.run([sys.executable,str(R/'research/translation_epoch74_vsc/fusion/build.py'),str(src),'--base','snace_vsc'],stdout=subprocess.DEVNULL,check=True,timeout=900)
 p=src/'solution.c';s=p.read_text().replace('#include "bridge.h"','#include "bridge.h"\n#include "pairs.h"').replace('    dt_frame_time = t;','    dt_frame_time = t;\n    if (!initialized) sf=0; else sf++;')
 hook='''    if(sf>0 && sf<1200 && sf%5==0) { const Pair *z=&pairs[sf/5-1]; int match=0;
      for(int c=0;c<nclones;c++) if(clones[c].dt_time==z->ta) match++;
      if(fabs(t-z->tb)>1e-9) fprintf(stderr,"BAD_TIME %d\\n",sf);
      int status=match==1?6:4;
#if ARM
      if(dt_queue(z->ta,t,z->v[0],z->v[1],z->v[2],0.0064,11.345)) {dt_apply(t);status=dt_status();} else status=7;
#endif
      fprintf(stderr,"EVENT %d %d\\n",sf,status);
    }
'''
 old='    dt_apply(t);\n    vision(frame);';assert s.count(old)==1;s=s.replace(old,'    vision(frame);\n'+hook);p.write_text(s)
 rows=sorted(rows,key=lambda x:x['raw_indices'][0]);assert len(rows)==239 and all(x['raw_indices']==[i*5,(i+1)*5] for i,x in enumerate(rows))
 head=['typedef struct {double ta,tb,v[3];} Pair;','static const Pair pairs[239]={']
 for x in rows:head.append('{%.17g,%.17g,{%s}},'%(*x['timestamps_s'],','.join('%.17g'%v for v in x['prediction_body_m'])))
 (src/'pairs.h').write_text('\n'.join(head+['};','static int sf;'])+'\n')
 pool=w/'pool';pool.mkdir(exist_ok=True);link=pool/f'{f}.zip'
 if not link.exists():link.symlink_to(S/'gen3/out/keep'/f'{f}.zip')
 out={'flight':f,'schedule':'fixed nonoverlapping grid 0,5,...,1195; require retained exact anchor','placement':'after vision before remaining A2','arms':{}}
 for name,arm in [('off',0),('cnn',1)]:
  b=w/('build_'+name);cfg=['cmake','-S',str(src),'-B',str(b),f'-DCMAKE_TOOLCHAIN_FILE={S}/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake','-DVIOBENCH_NATIVE_DIR=/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native',f'-DCMAKE_C_FLAGS=-DARM={arm}']
  for cmd in (cfg,['cmake','--build',str(b),'--parallel','1']):subprocess.run(cmd,stdout=subprocess.DEVNULL,check=True,timeout=900)
  score=run_guest_fast(b/'solution.wasm',pool,w/'scores',workers=1,name=name);row=json.loads(score.read_text())['rows'][0];assert row.get('completed') and not row.get('failure') and not row.get('filled_full',0),row
  log=next((score.parent/f/'report/logs').glob('*/stderr.txt')).read_text();assert 'BAD_TIME' not in log
  import re
  ev=[tuple(map(int,x)) for x in re.findall(r'^EVENT (\d+) (\d+)$',log,re.M)]
  out['arms'][name]={'ate_full_m':row['ate_full'],'events':len(ev),'status_counts':{str(k):sum(x[1]==k for x in ev) for k in (2,3,4,5,6,7)},'wasm_sha256':hashlib.sha256((b/'solution.wasm').read_bytes()).hexdigest()};result.write_text(json.dumps(out,indent=2)+'\n') if len(out['arms'])==2 else None
 out['seconds']=time.time()-start;result.write_text(json.dumps(out,indent=2)+'\n');return out
if __name__=='__main__':
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'); data={}
 for split in ('original24','cal24'):
  d=json.loads((R/f'research/translation_epoch74_vsc/evaluation/{split}_predictions.json').read_text())
  for x in d['rows']:
   if x['horizon_frames']==5:data.setdefault(x['flight_id'],[]).append(x)
 print('queued',len(data),'flights; 4 workers',flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
  futures={ex.submit(one,f,rows):f for f,rows in data.items()}
  for future in concurrent.futures.as_completed(futures):
   try:
    r=future.result();print(r['flight'],r['arms']['off']['ate_full_m'],r['arms']['cnn']['ate_full_m'],flush=True)
   except Exception as e: print('FAILED',futures[future],repr(e),flush=True)
