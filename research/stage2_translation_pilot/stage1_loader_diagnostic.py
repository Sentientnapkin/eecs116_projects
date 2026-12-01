#!/usr/bin/env python3
"""Few-update loader/debug diagnostic on Stage 1's six labels; never used for Stage 2 fitting."""
import hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import torch
D=Path(__file__).resolve().parent;SRC=D.parent/'stage1_20261128/translation_pose_labels'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
spec=importlib.util.spec_from_file_location('stage2_training',D/'train_pilot.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
torch.set_num_threads(1);torch.manual_seed(116)
flights=[]
for split in ('train','val'):
 for p in sorted(SRC.glob(f'{split}_*.npz')):
  with np.load(p,allow_pickle=False) as z:
   x={k:z[k].copy() for k in ('images0','input_frame_index_a','input_frame_index_b','input_duration_s','input_horizon_frames','input_imu_summary_mean_std','label_gt_body_displacement_m','calibration_K_128')}
   if x['calibration_K_128'].shape==(4,):
    fx,fy,cx,cy=x['calibration_K_128'];x['calibration_K_128']=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],np.float32)
   x['id']=str(z['source_id']);x['split']=split;x['setting_class']='diagnostic'
   flights.append(x)
assert len(flights)==6 and sum(f['split']=='train' for f in flights)==3
train=[]
for fi,f in enumerate(flights):
 if f['split']=='train':
  train.extend((fi,j) for j in range(len(f['input_duration_s'])))
Net=mod.model_defs(torch);model=Net();opt=torch.optim.Adam(model.parameters(),lr=.001)
rng=np.random.default_rng(116);losses=[]
for step in range(8):
 inds=rng.choice(len(train),size=8,replace=True);batch=np.asarray([train[i] for i in inds],dtype=np.int32)
 pair,aux,y=mod.torch_batch(torch,flights,batch,'cpu');opt.zero_grad();pred=model(pair,aux);loss=torch.nn.functional.smooth_l1_loss(pred,y);loss.backward();opt.step()
 if not torch.isfinite(loss) or not torch.isfinite(pred).all():raise RuntimeError('nonfinite debug update')
 losses.append(float(loss.detach()))
model.eval();val=[]
with torch.no_grad():
 for fi,f in enumerate(flights):
  if f['split']=='val':
   for j in (0, min(100,len(f['input_duration_s'])-1)):
    pair,aux,y=mod.torch_batch(torch,flights,np.asarray([[fi,j]],np.int32),'cpu');p=model(pair,aux)
    val.append({'flight':f['id'],'index':j,'finite':bool(torch.isfinite(p).all().item())})
    if not val[-1]['finite']:raise RuntimeError('nonfinite Stage1 validation-loader debug output')
out={'status':'passed_debug_only','role':'loader/model wiring diagnostic; not Stage2 training, tuning, model selection, or generalization evidence',
 'stage1_source':str(SRC),'train_flights':[f['id'] for f in flights if f['split']=='train'],'val_flights':[f['id'] for f in flights if f['split']=='val'],
 'updates':8,'seed':116,'loss_by_update':losses,'validation_forward_only':val,'parameter_count':sum(p.numel() for p in model.parameters()),
 'loader_input_contract':'images0 endpoints + IMU mean/std + duration + K5/K10 + normalized K intrinsics; GT body displacement target only',
 'training_source_hash':sha(D/'train_pilot.py'),'output_checkpoint':'none'}
(D/'stage1_loader_diagnostic.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:out[k] for k in ('status','updates','loss_by_update','parameter_count')},indent=2))
