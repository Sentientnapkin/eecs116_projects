#!/usr/bin/env python3
"""CPU-only, label-blind pair inference for a specific frozen evaluation record set."""
import argparse,hashlib,importlib.util,io,json,os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
AD=ROOT/'research/stage2_translation_adapter'
import sys; sys.path.insert(0,str(AD))
import adapter
ALLOWED=('images0','input_frame_index_a','input_frame_index_b','input_endpoint_times_s','input_horizon_frames','input_duration_s','input_imu_summary_mean_std','input_gyro_prefix_rotation_body','calibration_K_128','calibration_T_body_camera')
def atomic_json(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--model-source-root',required=True);ap.add_argument('--checkpoint',required=True);ap.add_argument('--expected-sha256',required=True);ap.add_argument('--records',required=True);ap.add_argument('--expected-ids',required=True);ap.add_argument('--split',required=True);ap.add_argument('--out',required=True);ap.add_argument('--batch-size',type=int,default=24);ap.add_argument('--threads',type=int,default=2);a=ap.parse_args()
 import torch
 torch.set_num_threads(max(1,min(2,int(a.threads))))
 records=json.loads(Path(a.records).read_text()); expected=sorted(json.loads(Path(a.expected_ids).read_text())); actual=sorted(str(r['id']) for r in records)
 if actual!=expected or len(actual)!=len(set(actual)): raise RuntimeError(f'{a.model}/{a.split}: record IDs differ from frozen expected IDs')
 ckpath=Path(a.checkpoint); blob=ckpath.read_bytes(); ckhash=hashlib.sha256(blob).hexdigest()
 if ckhash!=a.expected_sha256: raise RuntimeError('pinned best checkpoint SHA mismatch')
 ck=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False)
 src=Path(a.model_source_root)/'training_model.py'; spec=importlib.util.spec_from_file_location(f'model_{a.model}_training_model',src); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 model=mod.build_model(torch); model.load_state_dict(ck.get('model',ck.get('model_state_dict')));model.eval();norm=ck['normalization'];rows=[];skips=[]
 for rec in records:
  with np.load(rec['path'],allow_pickle=False) as z: data={k:z[k].copy() for k in ALLOWED}
  pairs=[]
  for j,h in enumerate(data['input_horizon_frames']):
   try:pairs.append((j,adapter.causal_pair_inputs(data,j)))
   except ValueError as e:
    if 'exact raw endpoint stride mismatch' in str(e):skips.append({'flight_id':rec['id'],'row_index':int(j),'reason':'exact_endpoint_stride_mismatch'});continue
    raise
  for lo in range(0,len(pairs),a.batch_size):
   batch=pairs[lo:lo+a.batch_size];x,aux=adapter.make_input_batch(torch,[p for _,p in batch],norm,'cpu')
   with torch.inference_mode():pred=model(x,aux).cpu().numpy()*norm['label_std']+norm['label_mean']
   for (j,p),y in zip(batch,pred):
    rows.append({'flight_id':rec['id'],'setting_class':rec.get('setting_class'),'row_index':int(j),'cache_indices':p['cache_indices'],'raw_indices':p['raw_indices'],'frame_pair':p['frame_pair'],'horizon_frames':p['horizon_frames'],'timestamps_s':p['timestamps_s'],'input_sha256':adapter.row_hash(p),'prediction_body_m':y.tolist()})
  print(f'{a.model} {a.split}: {rec["id"]} {len(pairs)} pairs',flush=True)
 perflight={eid:sum(r['flight_id']==eid for r in rows) for eid in expected}
 if skips or set(perflight.values())!={477}: raise RuntimeError(f'{a.model}/{a.split}: unexpected pair coverage per flight={perflight}, skips={len(skips)}')
 result={'schema':'stage2-scaling-causal-predictions-v1','model':a.model,'split':a.split,'checkpoint_path':str(ckpath.resolve()),'checkpoint_sha256':ckhash,'model_source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'records_sha256':hashlib.sha256(Path(a.records).read_bytes()).hexdigest(),'flight_ids':expected,'flight_pair_counts':perflight,'row_count':len(rows),'skipped_rows':skips,'input_contract':'only causal endpoint pixels, exact timestamps/raw indices, calibration, measured IMU summary and gyro prefix; labels/poses are not loaded','device':'cpu','threads':torch.get_num_threads(),'rows':rows}
 atomic_json(a.out,result);print(json.dumps({'model':a.model,'split':a.split,'rows':len(rows),'sha256':hashlib.sha256(Path(a.out).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':main()
