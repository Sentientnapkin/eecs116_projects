#!/usr/bin/env python3
"""Evaluate frozen K5 predictions on the unchanged production clone policy."""
import argparse, hashlib, json, math, os, subprocess, sys
from pathlib import Path
H = Path(__file__).resolve().parent
ROOT = H.parents[2]
SEB = ROOT.parent
EXPECTED = 'abc342aa87ad6cbc1d4f3bd6f5fa65834179a49a15a005a3f62a438986ad095e'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(); p.add_argument('--predictions',type=Path,required=True); p.add_argument('--flight',required=True); p.add_argument('--sigma',type=float,default=.35); a=p.parse_args()
 if not math.isfinite(a.sigma) or a.sigma <= 0: raise ValueError('invalid sigma')
 data=json.loads(a.predictions.read_text())
 if data['checkpoint_sha256'] != EXPECTED or data['split'] != 'frozen-24-VAL': raise ValueError('unmatched checkpoint or split')
 rows=[r for r in data['rows'] if r['flight_id']==a.flight and r['horizon_frames']==5]
 table={}
 for r in rows:
  x,y=r['raw_indices']; ts=r['timestamps_s']; v=r['prediction_body_m']
  if y-x != 5 or y%5 or x<0 or y in table or len(v)!=3 or not all(math.isfinite(float(z)) for z in (*ts,*v)) or ts[1]<=ts[0]: raise ValueError('malformed K5 row')
  table[y]=(x,ts,v)
 if sorted(table)!=list(range(5,1200,5)): raise ValueError('incomplete K5 prediction rows')
 work=H/'runs'/a.flight; work.mkdir(parents=True,exist_ok=True)
 subprocess.run([sys.executable,str(H/'build.py'),str(work/'src'),'--base','snace_vsc'],check=True,timeout=900)
 src=work/'src'/'solution.c'; s=src.read_text()
 header=['typedef struct { double start,end,x,y,z; int valid; } Cached;','static const Cached cached[1200] = {']
 for k,(x,t,v) in table.items(): header.append('[%d]={%.17g,%.17g,%.17g,%.17g,%.17g,1},'%(k,*t,*v))
 header+=['};','static int playback_frame, playback_last_end;']
 (work/'src'/'cached.h').write_text('\n'.join(header)+'\n')
 s=s.replace('#include "bridge.h"','#include "bridge.h"\n#include "cached.h"')
 s=s.replace('    dt_frame_time = t;','    dt_frame_time = t;\n    if (!initialized) { playback_frame = 0; playback_last_end = -1; } else playback_frame++;')
 hook='''    if (playback_frame < 1200 && cached[playback_frame].valid && playback_frame - 5 >= playback_last_end) {
        const Cached *z = &cached[playback_frame];
        if (fabs(t-z->end) < 1e-9) {
#if CACHED_ON
            if (dt_queue(z->start,t,z->x,z->y,z->z,SIGMA2,11.345)) {
                dt_apply(t);
                fprintf(stderr,"E74_EVENT %d %d\\n", playback_frame, dt_status());
                if (dt_status()==2 || dt_status()==3) playback_last_end=playback_frame;
            }
#else
            fprintf(stderr,"E74_CONTROL %d\\n", playback_frame);
#endif
        } else fprintf(stderr,"E74_TIME_MISMATCH %d %.17g %.17g\\n",playback_frame,t,z->end);
    }
'''
 s=s.replace('    dt_apply(t);\n    vision(frame);',hook+'    dt_apply(t);\n    vision(frame);'); src.write_text(s)
 pool=work/'pool'; pool.mkdir(exist_ok=True); episode=SEB/'gen3/out/keep'/f'{a.flight}.zip'
 if not episode.is_file(): raise FileNotFoundError(episode)
 link=pool/episode.name
 if not link.exists(): link.symlink_to(episode)
 sys.path.insert(0,str(ROOT)); from research.single_model.run_variant import run_guest_fast
 result={'flight':a.flight,'checkpoint_sha256':EXPECTED,'prediction_sha256':sha(a.predictions),'sigma_m':a.sigma,'covariance_m2':a.sigma**2,'gate':11.345,'workers':1,'arms':{}}
 for name,on in [('control',0),('fusion',1)]:
  cmd=['cmake','-S',str(work/'src'),'-B',str(work/f'out_{name}'),f'-DCMAKE_TOOLCHAIN_FILE={SEB}/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake','-DVIOBENCH_NATIVE_DIR=/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native',f'-DCMAKE_C_FLAGS=-DCACHED_ON={on} -DSIGMA2={a.sigma**2:.17g}']
  for command in (cmd,['cmake','--build',str(work/f'out_{name}'),'--parallel','1']): subprocess.run(command,check=True,timeout=900,stdout=subprocess.DEVNULL)
  score=run_guest_fast(work/f'out_{name}'/'solution.wasm',pool,work/'scores',workers=1,name=name)
  d=json.loads(score.read_text()); row=d['rows'][0]
  if not row.get('completed') or row.get('failure') or row.get('filled_full',0) or row.get('ate_full') is None: raise RuntimeError(str(row))
  logs=list((score.parent/a.flight/'report/logs').glob('*/stderr.txt')); log=logs[0].read_text()
  import re
  events=[tuple(map(int,x)) for x in re.findall(r'^E74_EVENT (\d+) (\d+)$',log,re.M)]
  mismatches=re.findall(r'^E74_TIME_MISMATCH .*$',log,re.M)
  if mismatches: raise RuntimeError('timestamp mismatch: '+str(mismatches[:3]))
  result['arms'][name]={'ate_full_m':row['ate_full'],'events':events,'score_path':str(score),'wasm_sha256':sha(work/f'out_{name}'/'solution.wasm')}
  (work/'result.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
if __name__=='__main__': main()
