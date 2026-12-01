#!/usr/bin/env python3
"""CPU-only paired error-correlation evaluation from pilot checkpoints."""
import json, os
from pathlib import Path
import numpy as np
import torch
from r4_rotation_pilot import (LABEL_ROOT,VAL_DIR,VAL_MANIFEST,CACHE,DEFAULT_OUT,
    RotationNet,load_split,flat_records,eval_arm,metrics)

def main():
    torch.set_num_threads(2)
    vm=json.loads(VAL_MANIFEST.read_text())
    ids=[r['id'] for r in vm['records']]
    meta={r['id']:{'setting_class':r['class'],'catalog':None,'scene':r['scene_key'],'glb':None} for r in vm['records']}
    imgs,recs=load_split(ids,'val',VAL_DIR,meta);flat=flat_records(recs)
    frames=torch.as_tensor(imgs,dtype=torch.uint8,device='cpu');results={}
    for arm,image in (('imu_only',False),('image_imu',True)):
        ckpt=DEFAULT_OUT/'checkpoints'/f'{arm}.pt'
        state=torch.load(ckpt,map_location='cpu',weights_only=False)
        model=RotationNet(image).eval();model.load_state_dict(state['model'])
        results[arm]=eval_arm(model,recs,flat,frames,torch.device('cpu'),arm)
    # Zero correction is exactly the raw-gyro error and therefore has unit
    # same-axis correlation wherever the validation error has nonzero variance.
    raw={r['id']:{'delta':np.zeros_like(r['target']),'Rgyro':r['Rgyro'],'Rgt':r['Rgt']} for r in recs}
    results['zero_gyro']=metrics(recs,raw,'zero_gyro')
    out=DEFAULT_OUT/'paired_error_correlation.json';out.write_text(json.dumps({
      'source':'local validation only; checkpoint inference plus SO(3) dot products',
      'correlation_definition':'Pearson per-axis between Log(Rgyro.T Rgt) and Log(Rpred.T Rgt), both camera-a tangent; also angle-magnitude Pearson and mean vector cosine',
      'arms':{a:m['model_error_vs_raw_gyro_error'] for a,m in results.items()}},indent=2)+'\n')
    print(json.dumps({'status':'complete','path':str(out),'arms':{a:m['model_error_vs_raw_gyro_error'] for a,m in results.items()}},indent=2))
if __name__=='__main__':main()
