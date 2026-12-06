#!/usr/bin/env python3
"""Freeze and metadata-only materialize CAL24 from untouched public VAL cache."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'research/stage2_translation_full'; sys.path.insert(0,str(D))
import data_pipeline as dp
OUT=ROOT/'research/measurement_calibration_round2'
def sha(p):
 h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def main():
 rows=dp.freeze_membership()[0]['val']; pilot=json.loads((ROOT/'research/stage2_translation_pilot/fixed_manifest.json').read_text()); exclude={r['id'] for r in pilot['val']}
 base=Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/strong')
 for fn in ('screen_manifest.json','confirm_manifest.json'): exclude.update(r['id'] for r in json.loads((base/fn).read_text()))
 depth=json.loads((ROOT/'research/stage2_depth_data/manifest_v2.json').read_text()); exclude.update(r['id'] for r in depth['val_membership'])
 cand=[]
 for r in rows:
  eid=r['id']; z=Path('/data/backups/rganapa/Sebastian/gen3/out/keep')/(eid+'.zip')
  if eid in exclude or not z.is_file() or not Path(r['cache_path']).is_file(): continue
  r=dict(r,local_zip=str(z)); cand.append(r)
 # deterministic hash ordering per class; take eight/class
 chosen=[]
 for cls in ('forest','room','warehouse'):
  cc=sorted((r for r in cand if r['setting_class']==cls),key=lambda r:hashlib.sha256(('measurement-calibration-round2-v1|'+r['id']).encode()).hexdigest())
  if len(cc)<8: raise RuntimeError(f'only {len(cc)} eligible {cls} CAL candidates')
  chosen += cc[:8]
 ids={r['id'] for r in chosen};
 if ids & exclude or len(ids)!=24: raise RuntimeError('CAL membership overlap/count gate failed')
 manifest={'schema':'measurement-calibration-cal24-v1','status':'frozen_before_target_access','selection':'SHA256(seed|flight_id) within class among local-zip and cache-backed public VAL after exclusions','seed':'measurement-calibration-round2-v1','test745_opened':False,'excluded_counts':{'frozen_model_val':24,'screen_confirmation':len(exclude)-24-len({r['id'] for r in depth['val_membership']}),'depth_val':len(depth['val_membership'])},'cal24':[{'id':r['id'],'setting_class':r['setting_class'],'cache_path':r['cache_path'],'local_zip':r['local_zip'],'cache_sha256':sha(r['cache_path']),'zip_sha256':sha(r['local_zip'])} for r in chosen]}
 (OUT/'cal24_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 dp.METADATA_CACHE=OUT/'metadata_cache'; dp.OUT=OUT/'data'; dp.METADATA_CACHE.mkdir(exist_ok=True)
 b=dp.load_builder(); fs=None
 for i,r in enumerate(chosen,1):
  ep,src,fs=dp._source_episode(b,r,'val',fs,[0]); payload,dropped=b.build_flight(ep,r,'val')
  with np.load(r['cache_path'],allow_pickle=False) as c: R=np.asarray(c['Rcum0'],np.float32).reshape(-1,3,3)
  payload['input_gyro_prefix_rotation_body']=R
  K=np.asarray(payload['calibration_K_128'],float)
  if K.shape==(4,): fx,fy,cx,cy=K; K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
  payload['calibration_K_128']=K
  out=OUT/'data'/f'{r["id"]}.npz'; out.parent.mkdir(exist_ok=True)
  np.savez_compressed(out,**payload)
  print(f'{i}/24 {r["id"]} pairs={len(payload["input_horizon_frames"])} dropped={dropped}',flush=True)
 print('materialized CAL24 labels; predictions not yet exported')
if __name__=='__main__':main()
