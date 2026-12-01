#!/usr/bin/env python3
"""Fixed-seed, two-arm bounded translation pilot on immutable flight manifests."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent; DATA=D/'data'; PY=sys.executable
SEED=116
EPOCH_CAP=20; PATIENCE=4; BATCH=64; DEADLINE_S=7200

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(p,obj):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n');os.replace(t,p)
def gpu7_state():
 try:
  x=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
  rows=[line.strip().split(',') for line in x.splitlines()]
  r=rows[7];return {'utilization_percent':int(r[1]),'memory_used_mib':int(r[2]),'memory_total_mib':int(r[3])}
 except Exception as e:return {'error':repr(e)}
def load_data():
 m=json.loads((D/'fixed_manifest.json').read_text());r=json.loads((D/'metadata_join_receipt.json').read_text())
 if r['manifest_sha256']!=sha(D/'fixed_manifest.json'):raise RuntimeError('manifest changed after labeling')
 flights=[]
 for split in ('train','val'):
  for rec in m[split]:
   p=DATA/f'{split}_{rec["id"]}.npz'
   with np.load(p,allow_pickle=False) as z:
    a={k:z[k].copy() for k in ('images0','input_frame_index_a','input_frame_index_b','input_duration_s','input_horizon_frames','input_imu_summary_mean_std','input_imu_summary_mask','label_gt_body_displacement_m','input_endpoint_times_s','calibration_K_128','input_imu_offsets','input_imu_timestamps_s')}
    raw_values=z['input_imu_values_body_si']
    sid=str(z['source_id'])
   if sid!=rec['id']:raise RuntimeError('shard flight ID mismatch')
   n=len(a['input_duration_s'])
   if a['label_gt_body_displacement_m'].shape!=(n,3):raise RuntimeError('target dimension mismatch')
   if not np.all(np.isfinite(a['input_imu_summary_mean_std'])) or not np.all(np.isfinite(a['label_gt_body_displacement_m'])):raise RuntimeError('nonfinite data')
   if a['input_imu_summary_mask'].shape!=(n,12) or not np.all(a['input_imu_summary_mask']==1) or not np.all(np.isfinite(raw_values)):raise RuntimeError('invalid causal IMU values/mask')
   if a['images0'].shape[1:]!=(96,128) or a['calibration_K_128'].shape not in ((3,3),(4,)):raise RuntimeError('pixel resolution/calibration mismatch')
   if not np.all(np.isfinite(a['calibration_K_128'])):raise RuntimeError('nonfinite camera calibration')
   if np.any((a['input_frame_index_a']<0)|(a['input_frame_index_a']>=len(a['images0']))|(a['input_frame_index_b']<0)|(a['input_frame_index_b']>=len(a['images0']))):raise RuntimeError('image endpoint bounds failure')
   if not set(np.unique(a['input_horizon_frames']).tolist()).issubset({5,10}):raise RuntimeError('unexpected horizon')
   if not np.allclose(a['input_duration_s'],a['input_horizon_frames']/20.,atol=.005):raise RuntimeError('duration/horizon mismatch')
   if not np.allclose(a['input_endpoint_times_s'][:,1]-a['input_endpoint_times_s'][:,0],a['input_duration_s'],atol=1e-6):raise RuntimeError('timestamp/duration mismatch')
   for q in range(n):
    lo,hi=a['input_imu_offsets'][q:q+2];ts=a['input_imu_timestamps_s'][lo:hi];t0,t1=a['input_endpoint_times_s'][q]
    if len(ts)<2 or np.any((ts<t0)|(ts>t1)):raise RuntimeError(f'causal IMU window invalid: {sid} row {q}')
   a.update(id=sid,split=split,setting_class=rec['setting_class'])
   flights.append(a)
 return m,flights

def model_defs(torch):
 from torch import nn
 class SmallPairCNN(nn.Module):
  def __init__(self):
   super().__init__()
   self.image=nn.Sequential(nn.Conv2d(2,8,5,2,2),nn.ReLU(),nn.Conv2d(8,16,3,2,1),nn.ReLU(),nn.Conv2d(16,24,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
   self.motion=nn.Sequential(nn.Linear(19,32),nn.ReLU())
   self.head=nn.Sequential(nn.Linear(56,48),nn.ReLU(),nn.Linear(48,3))
  def forward(self,pair,aux):return self.head(torch.cat([self.image(pair),self.motion(aux)],dim=1))
 return SmallPairCNN

def features(f,idx):
 K=f['calibration_K_128']; K=np.asarray(K,dtype=np.float32)
 if K.shape==(4,):intr=np.array([K[0]/128.,K[1]/96.,K[2]/128.,K[3]/96.],np.float32)
 elif K.shape==(3,3):intr=np.array([K[0,0]/128.,K[1,1]/96.,K[0,2]/128.,K[1,2]/96.],np.float32)
 else:raise RuntimeError(f'unexpected K_128 calibration shape {K.shape}')
 dt=np.asarray(f['input_duration_s'][idx],np.float32).reshape(-1,1)
 h=np.asarray(f['input_horizon_frames'][idx]); one=np.stack([h==5,h==10],1).astype(np.float32)
 return np.concatenate([f['input_imu_summary_mean_std'][idx],dt,one,np.tile(intr,(len(idx),1))],axis=1).astype(np.float32)

def items(flights,split):
 out=[]
 for fi,f in enumerate(flights):
  if f['split']==split:
   for j in range(len(f['input_duration_s'])):out.append((fi,j))
 return np.asarray(out,dtype=np.int32)
def batches(order,batch):
 for i in range(0,len(order),batch):yield order[i:i+batch]
def torch_batch(torch,flights,order,device):
 pair=[];aux=[];target=[]
 for fi,j in order:
  f=flights[int(fi)];a=int(f['input_frame_index_a'][j]);b=int(f['input_frame_index_b'][j])
  pair.append(np.stack([f['images0'][a],f['images0'][b]]))
  aux.append(features(f,np.array([j]))[0]);target.append(f['label_gt_body_displacement_m'][j])
 return (torch.from_numpy(np.asarray(pair,dtype=np.float32)/255.).to(device),
         torch.from_numpy(np.asarray(aux,dtype=np.float32)).to(device),
         torch.from_numpy(np.asarray(target,dtype=np.float32)).to(device))

def collect_predictions(torch,model,flights,order,device,cnn):
 if cnn:model.eval()
 preds={}
 context=torch.no_grad() if cnn else __import__('contextlib').nullcontext()
 with context:
  for batch in batches(order,BATCH):
   if cnn: pair,aux,y=torch_batch(torch,flights,batch,device);p=model(pair,aux).cpu().numpy()
   else:
    aux=np.stack([features(flights[int(fi)],np.array([int(j)]))[0] for fi,j in batch])
    p=model.predict(aux)
   for (fi,j),v in zip(batch,p):preds.setdefault(int(fi),{})[int(j)]=v
 return preds

def evaluate(flights,order,pred):
 errors=[];axis=[];bias=[];flight_rows={};speeds=[]
 allowed={int(fi) for fi,_ in order}
 for fi,f in enumerate(flights):
  if fi not in allowed or fi not in pred:continue
  ix=np.array(sorted(pred[fi]),dtype=int);P=np.stack([pred[fi][int(j)] for j in ix]);Y=f['label_gt_body_displacement_m'][ix]
  err=P-Y;norm=np.linalg.norm(err,axis=1); ae=np.abs(err)
  e5=norm[f['input_horizon_frames'][ix]==5];e10=norm[f['input_horizon_frames'][ix]==10]
  speed=np.linalg.norm(Y,axis=1)/f['input_duration_s'][ix]
  rel=np.abs(np.linalg.norm(P,axis=1)-np.linalg.norm(Y,axis=1))/np.maximum(np.linalg.norm(Y,axis=1),1e-9)
  cond={str(t):float(np.mean(rel[speed>=t])) if np.any(speed>=t) else None for t in (0.1,0.5,1.0)}
  # Lag-one autocorrelation of the residual norm by horizon, with samples sorted by start time.
  lc={}
  for h in (5,10):
   jj=ix[f['input_horizon_frames'][ix]==h];jj=jj[np.argsort(f['input_endpoint_times_s'][jj,0])]
   rr=np.array([np.linalg.norm(pred[fi][int(j)]-f['label_gt_body_displacement_m'][j]) for j in jj])
   lc[str(h)]=float(np.corrcoef(rr[:-1],rr[1:])[0,1]) if len(rr)>2 and np.std(rr[:-1])>0 and np.std(rr[1:])>0 else None
  row={'flight_id':f['id'],'setting_class':f['setting_class'],'examples':len(ix),'K5_count':int(len(e5)),'K10_count':int(len(e10)),
       'displacement_error_norm_mean_m':float(norm.mean()),'displacement_error_norm_median_m':float(np.median(norm)),
       'displacement_error_norm_p90_m':float(np.quantile(norm,.9)),'K5_error_norm_mean_m':float(e5.mean()),'K10_error_norm_mean_m':float(e10.mean()),
       'axis_mae_m':ae.mean(0).tolist(),'persistent_bias_body_xyz_m':err.mean(0).tolist(),
       'speed_conditioned_relative_magnitude_error':cond,'residual_norm_lag1_autocorrelation_by_horizon':lc}
  errors.extend(norm);axis.extend(ae);bias.extend(err);speeds.extend(speed);flight_rows[f['id']]=row
 # Equal weight over flights, then mean over K horizons (per flight has nearly balanced counts).
 perflight=list(flight_rows.values())
 mean=lambda k:float(np.mean([x[k] for x in perflight])) if perflight else None
 return {'flight_count':len(perflight),'example_count':int(sum(x['examples'] for x in perflight)),
   'flight_weighted_displacement_error_norm_mean_m':mean('displacement_error_norm_mean_m'),
   'flight_weighted_K5_error_norm_mean_m':mean('K5_error_norm_mean_m'),'flight_weighted_K10_error_norm_mean_m':mean('K10_error_norm_mean_m'),
   'flight_weighted_axis_mae_m':np.mean([x['axis_mae_m'] for x in perflight],axis=0).tolist() if perflight else None,
   'flight_weighted_persistent_bias_body_xyz_m':np.mean([x['persistent_bias_body_xyz_m'] for x in perflight],axis=0).tolist() if perflight else None,
   'pooled_error_norm_percentiles_m':{str(q):float(np.quantile(errors,q)) for q in (.5,.9,.95,.99)} if len(errors) else {},
   'flight_weighted_lag1_residual_norm_autocorrelation_by_horizon':{str(h):float(np.nanmean([row['residual_norm_lag1_autocorrelation_by_horizon'][str(h)] for row in perflight if row['residual_norm_lag1_autocorrelation_by_horizon'][str(h)] is not None])) if any(row['residual_norm_lag1_autocorrelation_by_horizon'][str(h)] is not None for row in perflight) else None for h in (5,10)},
   'per_flight':flight_rows,'gravity_vertical_metrics':'not computed; model and evaluation use body-frame displacement and no GT gravity input',
   'uncertainty_calibration':'not applicable; deterministic model has no uncertainty head'}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a=ap.parse_args()
 import torch
 torch.set_num_threads(1);torch.manual_seed(SEED);np.random.seed(SEED)
 manifest,flights=load_data();train=items(flights,'train');val=items(flights,'val')
 if len(train)==0 or len(val)==0:raise RuntimeError('empty fixed split')
 device='cpu' if a.device=='cpu' else ('cuda' if a.device=='cuda' or (a.device=='auto' and torch.cuda.is_available()) else 'cpu')
 out={'status':'smoke' if a.smoke else 'training','seed':SEED,'manifest_sha256':sha(D/'fixed_manifest.json'),'dataset_receipt_sha256':sha(D/'metadata_join_receipt.json'),
      'train_flights':int(sum(f['split']=='train' for f in flights)),'val_flights':int(sum(f['split']=='val' for f in flights)),
      'train_examples':len(train),'val_examples':len(val),'device':device,'gpu7_preflight':gpu7_state(),
      'fixed_hyperparameters':{'epochs_cap':EPOCH_CAP,'early_stopping':'patience=4 epochs on equal-flight-weighted validation mean displacement norm; fixed before training',
       'batch_size':BATCH,'seed':SEED,'optimizer':'AdamW lr=0.001 weight_decay=0.0001','loss':'mean SmoothL1 displacement loss','no_architecture_selection':True},'arms':{}}
 atomic_json(D/'training_status.json',out)
 # Real four-example batch smoke exercises both actual architecture input paths before any longer run.
 Net=model_defs(torch);model=Net().to(device)
 smoke=[]
 for fi,f in enumerate(flights):
  if f['split']!='train':continue
  for h in (5,10):
   smoke.append((fi,int(np.flatnonzero(f['input_horizon_frames']==h)[0])))
  if len(smoke)>=4:break
 ob=np.asarray(smoke,dtype=np.int32);pb,ab,yb=torch_batch(torch,flights,ob,device);pr=model(pb,ab);loss=torch.nn.functional.smooth_l1_loss(pr,yb);loss.backward()
 if not torch.isfinite(loss) or not torch.isfinite(pr).all():raise RuntimeError('real minibatch smoke produced nonfinite output/loss')
 out['real_batch_smoke']={'status':'passed','batch_size':4,'horizons_frames':[5,10,5,10],'image_pair_shape':list(pb.shape),'aux_shape':list(ab.shape),'target_shape':list(yb.shape),'finite_gradients':all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())}
 atomic_json(D/'training_status.json',out)
 if a.smoke:
  out['status']='minibatch_smoke_passed';atomic_json(D/'training_status.json',out);print(json.dumps(out,indent=2));return
 if device=='cuda':
  if torch.cuda.device_count()!=1: raise RuntimeError('must set CUDA_VISIBLE_DEVICES=7 before launch; exactly one visible device required')
  torch.cuda.reset_peak_memory_stats()
 start=time.time(); deadline=start+DEADLINE_S
 # Baseline: train-only standardized ridge regression over physical IMU summary + dt + exact horizon + calibration.
 trX=np.stack([features(f,np.arange(len(f['input_duration_s']))) for f in flights if f['split']=='train']).reshape(-1,19)
 trY=np.concatenate([f['label_gt_body_displacement_m'] for f in flights if f['split']=='train'])
 mu=trX.mean(0);sd=trX.std(0);sd[sd<1e-6]=1.;XZ=(trX-mu)/sd;A=np.c_[XZ,np.ones(len(XZ))]
 ridge=np.eye(A.shape[1],dtype=np.float64);ridge[-1,-1]=0.;coef=np.linalg.solve(A.T@A+ridge,A.T@trY)
 class Ridge:
  def predict(self,x):return ((x-mu)/sd)@coef[:-1]+coef[-1]
 ridge=Ridge();rp_train=collect_predictions(torch,ridge,flights,train,'cpu',False);rp_val=collect_predictions(torch,ridge,flights,val,'cpu',False)
 trm=evaluate(flights,train,rp_train); vam=evaluate(flights,val,rp_val)
 out['arms']['imu_dt_intrinsics_ridge']={'model':'fixed ridge alpha=1; fit on train examples only','train':trm,'val':vam,'parameter_count':int(coef.size),
   'train_val_gap_m':vam['flight_weighted_displacement_error_norm_mean_m']-trm['flight_weighted_displacement_error_norm_mean_m']}
 atomic_json(D/'training_status.json',out)
 # Zero-motion baseline uses no fitted parameters.
 zp={}
 for fi,j in np.concatenate([train,val]):
  f=flights[int(fi)];zp.setdefault(int(fi),{})[int(j)]=np.zeros(3,dtype=np.float32)
 out['arms']['zero_motion']={'model':'predict zero body displacement','parameter_count':0,'train':evaluate(flights,train,zp),'val':evaluate(flights,val,zp)}
 atomic_json(D/'training_status.json',out)
 # One fixed small image-pair + IMU + intrinsics arm. No architecture/hyperparameter search.
 best_path=D/'best_small_pair_cnn.pt';curve=[];best=float('inf');best_epoch=0;stale=0;steps=0
 model=Net().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);nparam=sum(p.numel() for p in model.parameters())
 rng=np.random.default_rng(SEED)
 for epoch in range(1,EPOCH_CAP+1):
  if time.time()>deadline:raise TimeoutError('two-hour GPU pilot budget reached')
  model.train();order=train.copy();rng.shuffle(order);losses=[]
  for batch in batches(order,BATCH):
   pb,ab,yb=torch_batch(torch,flights,batch,device);opt.zero_grad(set_to_none=True);pred=model(pb,ab);L=torch.nn.functional.smooth_l1_loss(pred,yb)
   L.backward();opt.step();losses.append(float(L.detach().cpu()));steps+=1
  vp=collect_predictions(torch,model,flights,val,device,True);vm=evaluate(flights,val,vp)['flight_weighted_displacement_error_norm_mean_m']
  curve.append({'epoch':epoch,'optimizer_steps_cumulative':steps,'train_smooth_l1_mean':float(np.mean(losses)),'val_flight_weighted_error_norm_mean_m':vm})
  out['arms']['small_pair_cnn']={'model':'2-image-channel CNN + physical IMU summary + dt + K5/K10 indicator + normalized K intrinsics','parameter_count':int(nparam),'optimizer_steps':steps,'curve':curve,'status':'running'}
  if vm<best:
   best=float(vm);best_epoch=epoch;stale=0
   temp=best_path.with_suffix('.pt.tmp');torch.save({'state_dict':model.state_dict(),'epoch':epoch,'validation_metric':best,'manifest_sha256':out['manifest_sha256'],'seed':SEED},temp);os.replace(temp,best_path)
  else:stale+=1
  out['arms']['small_pair_cnn']['best_epoch']=best_epoch;out['arms']['small_pair_cnn']['early_stopping_patience_remaining']=PATIENCE-stale
  atomic_json(D/'training_status.json',out)
  if stale>=PATIENCE:break
 model.load_state_dict(torch.load(best_path,map_location=device,weights_only=True)['state_dict'])
 ptrain=collect_predictions(torch,model,flights,train,device,True);pval=collect_predictions(torch,model,flights,val,device,True)
 arm={'model':'2-image-channel CNN + physical IMU summary + dt + K5/K10 indicator + normalized K intrinsics','parameter_count':int(nparam),'optimizer_steps':steps,
  'epochs_completed':epoch,'best_epoch':best_epoch,'early_stopping_patience':PATIENCE,'best_validation_metric_m':best,'train':evaluate(flights,train,ptrain),'val':evaluate(flights,val,pval),
  'train_val_gap_m':evaluate(flights,val,pval)['flight_weighted_displacement_error_norm_mean_m']-evaluate(flights,train,ptrain)['flight_weighted_displacement_error_norm_mean_m'],
  'checkpoint':str(best_path),'checkpoint_sha256':sha(best_path),'curve':curve,'model_seed':SEED,'early_stop_status':'patience_reached' if stale>=PATIENCE else ('completed_20_epochs' if epoch==EPOCH_CAP else 'time_budget')}
 out['arms']['small_pair_cnn']=arm
 out.update(status='training_complete',elapsed_seconds=time.time()-start,epochs_cap=EPOCH_CAP,compute={'device':device,'gpu7_final':gpu7_state(),'peak_cuda_memory_bytes':int(torch.cuda.max_memory_allocated()) if device=='cuda' else None,'time_budget_seconds':DEADLINE_S},
  data_limits={'selected_train_flights':96,'selected_val_flights':24,'available_train_cache_membership':9682,'available_val_cache_membership':749,'selected_subset_not_saturated':True,'heldout_flight_evaluation_only':True,'screen_confirmation_and_test745_touched':False,'unseen_scene_claim':False})
 out['source_hashes']={'training_script_sha256':sha(Path(__file__)),'manifest_sha256':sha(D/'fixed_manifest.json'),'receipt_sha256':sha(D/'metadata_join_receipt.json')}
 atomic_json(D/'training_status.json',out);print(json.dumps({'status':out['status'],'elapsed_seconds':out['elapsed_seconds'],'epochs':epoch,'steps':steps,'val_error':arm['val']['flight_weighted_displacement_error_norm_mean_m']},indent=2))
if __name__=='__main__':main()
