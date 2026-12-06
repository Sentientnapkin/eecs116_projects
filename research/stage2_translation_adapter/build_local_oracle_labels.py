#!/usr/bin/env python3
"""Create explicitly target-only K10 oracle rows for local backend controls."""
import hashlib,json,os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
PRED=HERE/'artifacts/val_predictions.json'; FUS=HERE/'artifacts/fusion_status.json'
OUT=HERE/'artifacts/local_oracle/gt_k10_labels.json'

def main():
 d=json.loads(PRED.read_text()); fusion=json.loads(FUS.read_text())
 ids=sorted({k.split('/')[0] for k in fusion['arms'] if isinstance(fusion['arms'][k],dict) and k.endswith('/cached_translation')})
 modelrows={(r['flight_id'],tuple(r['raw_indices']),int(r['horizon_frames'])):r for r in d['rows']}
 rows=[]
 for eid in ids:
  p=ROOT/'research/stage2_translation_intermediate/data/val'/f'{eid}.npz'
  # This artifact builder explicitly reads targets only for offline diagnostic labels.
  with np.load(p,allow_pickle=False) as z:
   horizons=z['input_horizon_frames']; ia=z['input_frame_index_a']; ib=z['input_frame_index_b']; times=z['input_endpoint_times_s']; target=z['label_gt_body_displacement_m']
   for j,h in enumerate(horizons):
    if int(h)!=10: continue
    a,b=int(ia[j])*5,int(ib[j])*5
    if b%10: continue
    key=(eid,(a,b),10)
    if key not in modelrows: raise RuntimeError(f'missing exact base model endpoint identity {key}')
    mr=modelrows[key]
    if mr['frame_pair']!=[a,b] or b-a!=10 or not np.allclose(mr['timestamps_s'],times[j],rtol=0,atol=1e-9): raise RuntimeError(f'endpoint convention/timestamp mismatch {key}')
    y=np.asarray(target[j],float)
    rows.append({'flight_id':eid,'cache_indices':[int(ia[j]),int(ib[j])],'raw_indices':[a,b],'frame_pair':[a,b],
      'horizon_frames':10,'timestamps_s':np.asarray(times[j],float).tolist(),'target_row_index':int(j),
      'prediction_body_m':y.tolist(),'source':'label_gt_body_displacement_m','deployment_eligible':False,'inference_eligible':False})
 if len(rows)!=357 or any(sum(r['flight_id']==eid for r in rows)!=119 for eid in ids): raise RuntimeError('oracle GT artifact must contain same 119 exact pairs per selected flight')
 out={'schema':'causal-finite-relative-translation-v1','split':'frozen-24-VAL-local-oracle-label','provenance':'label_gt_body_displacement_m','local_diagnostic_only':True,'deployment_eligible':False,'inference_eligible':False,
  'flight_ids':ids,'pair_count':len(rows),'pair_policy':'same exact raw `(k-10,k)` as local fusion filter for k=10,...,1190','body_frame':'older body frame; R_world_body(t0).T @ (p1-p0)',
  'source_prediction_artifact_sha256':hashlib.sha256(PRED.read_bytes()).hexdigest(),'rows':rows}
 OUT.parent.mkdir(parents=True,exist_ok=True); tmp=OUT.with_suffix('.json.tmp'); tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); os.replace(tmp,OUT)
 print(json.dumps({'artifact':str(OUT),'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),'pair_count':len(rows),'flight_ids':ids,'deployment_eligible':False,'inference_eligible':False},indent=2))
if __name__=='__main__':main()
