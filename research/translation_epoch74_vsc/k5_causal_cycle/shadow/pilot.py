#!/usr/bin/env python3
"""Matched K5 replay on frozen VAL; production adaptive clones and A2 preserved."""
import argparse,hashlib,json,math,os,re,subprocess,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; ROOT=H.parents[3]; SEB=ROOT.parent
P=ROOT/'research/translation_epoch74_vsc/evaluation/original24_predictions.json'
RECS=ROOT/'research/stage2_translation_512_evaluation/artifacts/512/records/original24_records.json'
SHA='abc342aa87ad6cbc1d4f3bd6f5fa65834179a49a15a005a3f62a438986ad095e'
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--flight',required=True);ap.add_argument('--seed',type=int,default=741);ap.add_argument('--schedule',action='store_true');ap.add_argument('--audit',action='store_true');a=ap.parse_args()
 data=json.loads(P.read_text());assert data['checkpoint_sha256']==SHA and data['split']=='frozen-24-VAL'
 rec=next(x for x in json.loads(RECS.read_text()) if x['id']==a.flight);z=np.load(rec['path']); rows=[x for x in data['rows'] if x['flight_id']==a.flight and x['horizon_frames']==5]
 assert np.linalg.norm(z['calibration_T_body_camera'][:3,3]) < 1e-12, 'camera/body lever arm requires validation'
 lut={(int(x),int(y)):i for i,(x,y) in enumerate(zip(z['input_frame_index_a'],z['input_frame_index_b']))}; rng=np.random.default_rng(a.seed)
 table=[]
 for r in rows:
  x,y=r['raw_indices']; i=lut[tuple(r['cache_indices'])]; ts=r['timestamps_s']; assert np.allclose(ts,z['input_endpoint_times_s'][i],atol=1e-10,rtol=0)
  gt=z['label_gt_body_displacement_m'][i];pred=np.array(r['prediction_body_m']); noise=rng.normal(0,.065/np.sqrt(3),3)
  assert y-x==5 and y%5==0 and np.isfinite(np.r_[gt,pred,ts]).all();table.append((y,*ts,*gt,*(gt+noise),*pred))
 assert sorted(x[0] for x in table)==list(range(5,1200,5))
 if a.schedule:
  sched=ROOT/'research/translation_epoch74_vsc/k5_cycle/schedule'; dense=json.loads((sched/f'{a.flight}_dense.json').read_text())['rows']; events=json.loads((sched/f'{a.flight}_clone_events.json').read_text())['clone_events']; selected={(e['anchor_frame'],e['endpoint_frame']) for e in events if e['nonoverlap_selected']}; table=[]
  for r in dense:
   if (r['anchor_frame'],r['endpoint_frame']) not in selected: continue
   gt=np.array(r['interpolated_gt_body_m']); pred=np.array(r['prediction_body_m']); noise=rng.normal(0,.065/np.sqrt(3),3)
   table.append((r['endpoint_frame'],r['anchor_time_s'],r['endpoint_time_s'],*gt,*(gt+noise),*pred))
  assert len(table)==len(selected)

 work=H/'runs'/(a.flight+('-schedule' if a.schedule else ''));work.mkdir(parents=True,exist_ok=True)
 subprocess.run([sys.executable,str(ROOT/'research/translation_epoch74_vsc/fusion/build.py'),str(work/'src'),'--base','snace_vsc'],check=True,stdout=subprocess.DEVNULL)
 src=work/'src/solution.c';s=src.read_text();head=['typedef struct { double start,end,gt[3],noisy[3],pred[3]; int valid; } Cached;','static const Cached cached[1200] = {']
 for y,t0,t1,*v in table:head.append('[%d]={%.17g,%.17g,{%s},{%s},{%s},1},'%(y,t0,t1,','.join('%.17g'%x for x in v[:3]),','.join('%.17g'%x for x in v[3:6]),','.join('%.17g'%x for x in v[6:])))
 head+=['};','static int playback_frame;'];(work/'src/cached.h').write_text('\n'.join(head)+'\n')
 s=s.replace('#include "bridge.h"','#include "bridge.h"\n#include "cached.h"').replace('    dt_frame_time = t;','    dt_frame_time = t;\n    if (!initialized) playback_frame = 0; else playback_frame++;')
 hook="""    if(playback_frame<1200 && cached[playback_frame].valid) sh_capture(0,t,&cached[playback_frame]);
    dt_apply(t);
    vision(frame);
    if(playback_frame<1200 && cached[playback_frame].valid) sh_capture(1,t,&cached[playback_frame]);
    sh_record();"""
 s=s.replace('    dt_apply(t);\n    vision(frame);',hook);src.write_text(s)
 src.write_text(src.read_text().replace('#include "cached.h"','#include "cached.h"\n#include "shadow.h"'))
 # shadow.h needs estimator declarations and factor functions, so include it after bridge.h.
 ss=src.read_text().replace('#include "bridge.h"\n#include "cached.h"\n#include "shadow.h"','#include "cached.h"\n#include "bridge.h"\n#include "shadow.h"');src.write_text(ss)
 (work/'src/shadow.h').write_text((H/('shadow_audit.h' if a.audit else 'shadow.h')).read_text())
 pool=work/'pool';pool.mkdir(exist_ok=True);ep=SEB/'gen3/out/keep'/f'{a.flight}.zip';assert ep.is_file();link=pool/ep.name
 if not link.exists():link.symlink_to(ep)
 sys.path.insert(0,str(ROOT));from research.single_model.run_variant import run_guest_fast
 out={'flight':a.flight,'setting':rec['setting_class'],'checkpoint_sha256':SHA,'prediction_sha256':digest(P),'noise_seed':a.seed,'noise_axis_sigma_m':.065/math.sqrt(3),'candidate_count':len(table),'arms':{}}
 for name,arm,sigma in [('shadow',0,.08)]:
  b=work/f'out_{name}';cmd=['cmake','-S',str(work/'src'),'-B',str(b),f'-DCMAKE_TOOLCHAIN_FILE={SEB}/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake','-DVIOBENCH_NATIVE_DIR=/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native',f'-DCMAKE_C_FLAGS=-DARM={arm} -DSIGMA2={sigma*sigma:.17g}']
  for c in [cmd,['cmake','--build',str(b),'--parallel','1']]:subprocess.run(c,check=True,stdout=subprocess.DEVNULL,timeout=900)
  score=run_guest_fast(b/'solution.wasm',pool,work/'scores',workers=1,name=name);row=json.loads(score.read_text())['rows'][0];assert row.get('completed') and not row.get('failure') and not row.get('filled_full',0),row
  log=next((score.parent/a.flight/'report/logs').glob('*/stderr.txt')).read_text();assert 'MATCH_TIME' not in log
  events=[list(map(int,v)) for v in re.findall(r'^MATCH_EVENT (\d+) (\d+)$',log,re.M)]
  out['arms'][name]={'ate_full_m':row['ate_full'],'events':events,'counts':{str(k):sum(v[1]==k for v in events) for k in (2,3,4,5,6,7)},'wasm_sha256':digest(b/'solution.wasm')};(work/'result.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:{'ate':v['ate_full_m'],'counts':v['counts']} for k,v in out['arms'].items()}),flush=True)
if __name__=='__main__':main()
