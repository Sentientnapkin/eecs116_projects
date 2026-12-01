#!/usr/bin/env python3
"""CPU inference of the existing direct displacement model on the matching wa windows."""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
GEOM=ROOT/'research/stage3_depth_translation_geometry'
MODEL=ROOT/'research/stage2_translation_intermediate'
EID='s3v3va-wa-9300313'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def main():
 sys.path.insert(0,str(MODEL));import training as tr
 result=json.loads((GEOM/'results.json').read_text())
 manifest=json.loads((MODEL/'data_manifest.json').read_text())
 rec=next(r for r in manifest['data_shards']['val'] if r['id']==EID)
 rec={**rec,'path':Path(rec['path'])}
 ckpath=MODEL/'artifacts/checkpoint_best.pt';ck=torch.load(ckpath,map_location='cpu',weights_only=False)
 net=tr.build_model(torch);net.load_state_dict(ck['model']);net.eval();torch.set_num_threads(1)
 store=tr.ShardStore(1);store.require_gyro_prefix=True
 rows=[];refs=[];wins=[]
 shard=np.load(rec['path'],allow_pickle=False)
 depth=np.load(ROOT/'research/stage2_depth_data/out'/(EID+'.npz'),allow_pickle=False)
 for w in result['windows']:
  if w['id']!=EID:continue
  ci,end=w['cache_indices']; ids=np.flatnonzero((shard['input_frame_index_a']==ci)&
      (shard['input_frame_index_b']==end)&(shard['input_horizon_frames']==10))
  if len(ids)!=1:raise RuntimeError(f'{w["window_id"]}: expected one direct-model row, got {len(ids)}')
  rows.append(int(ids[0]));refs.append([0,int(ids[0])]);wins.append(w)
 if len(wins)!=20:raise RuntimeError(f'expected 20 matching direct-model windows, got {len(wins)}')
 with torch.no_grad():
  x,aux,y=tr.make_batch(torch,store,[rec],np.asarray(refs,np.int32),ck['normalization'],'cpu')
  pred=net(x,aux).numpy()*ck['normalization']['label_std']+ck['normalization']['label_mean']
  labels=y.numpy()*ck['normalization']['label_std']+ck['normalization']['label_mean']
 out=[]
 for i,(w,p,yl) in enumerate(zip(wins,pred,labels)):
  gt=np.asarray(w['gt_body_displacement_m'])
  row={'window_id':w['window_id'],'direct_prediction_body_m':p.tolist(),
      'metadata_gt_body_m':gt.tolist(),'translation_shard_label_body_m':yl.tolist(),
      'direct_endpoint_norm_error_m':float(np.linalg.norm(p-gt)),
      'shard_label_metadata_gt_delta_m':float(np.linalg.norm(yl-gt)),'arms':{}}
  for arm in ('learned_depth_gt_rotation','learned_depth_gyro_rotation','gt_depth_gt_rotation','gt_depth_gyro_rotation'):
   geom=w['arms'][arm]
   if geom.get('status')=='ok':
    e=float(geom['endpoint_norm_error_m']);ed=float(np.linalg.norm(p-gt))
    row['arms'][arm]={'geometric_endpoint_error_m':e,'direct_endpoint_error_m':ed,
       'geometric_minus_direct_m':e-ed,'geometric_win':bool(e<ed)}
   else:row['arms'][arm]={'geometric_failure_status':geom.get('status'),'direct_endpoint_error_m':float(np.linalg.norm(p-gt))}
  out.append(row)
 direct_err=[r['direct_endpoint_norm_error_m'] for r in out]
 summary={'pairs':len(out),'direct_error_m':{'median':float(np.median(direct_err)),'mean':float(np.mean(direct_err))},
   'same_pair_comparisons':{}}
 for arm in ('learned_depth_gt_rotation','learned_depth_gyro_rotation','gt_depth_gt_rotation','gt_depth_gyro_rotation'):
  valid=[r['arms'][arm] for r in out if 'geometric_endpoint_error_m' in r['arms'][arm]]
  summary['same_pair_comparisons'][arm]={'attempted':len(out),'geometric_success':len(valid),
    'geometric_coverage':len(valid)/len(out),'paired_direct_error_median':float(np.median([r['direct_endpoint_error_m'] for r in valid])) if valid else None,
    'geometric_error_median':float(np.median([r['geometric_endpoint_error_m'] for r in valid])) if valid else None,
    'geometric_win_count':sum(r['geometric_win'] for r in valid),'paired_count':len(valid)}
 result={'status':'complete','comparison_scope':'warehouse only: direct-model frozen validation shard contains this flight; exact same 20 cache-index pairs, 10-sample/0.5 s horizon',
   'direct_model':'stage2_translation_intermediate best checkpoint; 96-train/24-validation corpus, selected at epoch 86; this held-out flight participated in validation/model selection',
   'direct_checkpoint_sha256':sha(ckpath),'direct_training_manifest_sha256':ck['manifest_sha256'],
   'direct_training_source_sha256':ck['training_source_sha256'],'direct_model_source_sha256':ck['model_source_sha256'],
   'test745_opened':False,'summary':summary,'windows':out}
 (GEOM/'direct_baseline.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'summary':summary},indent=2))

if __name__=='__main__':main()
