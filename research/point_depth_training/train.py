#!/usr/bin/env python3
"""CPU point-depth fine tuning using existing expanded rendered optical-Z shards."""
import argparse,hashlib,json,os,signal,sys,time,traceback
from pathlib import Path
import cv2,numpy as np,torch
import torch.nn as nn,torch.nn.functional as F
from backbone import build_model
ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent; DEPTH=ROOT/'research/stage2_depth_full';GEO=ROOT/'research/stage3_depth_geometry_eval'
sys.path.insert(0,str(DEPTH));import training as core
cv2.setNumThreads(1);torch.set_num_threads(4);torch.set_num_interop_threads(1)
STOP=False
def stop(sig,frame):
 global STOP;STOP=True
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
def sha(p):return core.sha256(Path(p))
def js(path,obj):core.atomic_json(path,obj)
def save(path,obj):core.atomic_save(torch,path,obj)

class PointNet(nn.Module):
 def __init__(self):
  super().__init__();self.backbone=build_model(torch,16,.1,100.);self.head=nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1));nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,x,xy):
  grid=xy.clone();grid[:,:,0]=(grid[:,:,0]+.5)*2/128-1;grid[:,:,1]=(grid[:,:,1]+.5)*2/96-1;grid=grid[:,None,:,:]
  # Interpolate metric depth exactly like the existing adapter, then sample queries.
  dense=F.interpolate(torch.exp(self.backbone(x))[:,None],size=(96,128),mode='bilinear',align_corners=False);z=F.grid_sample(dense,grid,mode='bilinear',align_corners=False,padding_mode='border')[:,0,0,:].clamp_min(.1)
  local=F.grid_sample(x,grid,mode='bilinear',align_corners=False,padding_mode='border')[:,:,0,:].transpose(1,2);base=z.log();delta=.5*torch.tanh(self.head(torch.cat((local,base[:,:,None]),dim=2))[:,:,0]);return (base+delta).clamp(np.log(.1),np.log(100.))

def batch(store,recs,refs):
 xx,yy=np.meshgrid(np.arange(128,dtype=np.float32),np.arange(96,dtype=np.float32));xs=[];pts=[];zs=[];masks=[]
 for fi,j in refs:
  a=store.get(recs[int(fi)]);j=int(j);im=a['gray'][j];K=core._K_for_frame(a,j);x=np.stack((im.astype(np.float32)/255,(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1]));corners=cv2.goodFeaturesToTrack(im,maxCorners=128,qualityLevel=.012,minDistance=5,blockSize=5);p=np.zeros((128,2),np.float32);z=np.ones(128,np.float32);mask=np.zeros(128,bool)
  if corners is not None:
   c=corners[:,0];n=len(c);p[:n]=c;xi=np.rint(c[:,0]).astype(int);yi=np.rint(c[:,1]).astype(int);d=a['depth_m'][j,yi,xi].astype(np.float32);v=a['valid'][j,yi,xi].astype(bool)&~a['edge'][j,yi,xi].astype(bool)&np.isfinite(d)&(d>.1)&(d<100);z[:n]=np.where(v,d,1);mask[:n]=v
  xs.append(x);pts.append(p);zs.append(z);masks.append(mask)
 return tuple(torch.from_numpy(np.stack(t)) for t in (xs,pts,zs,masks))

def run_eval(model,baseline,records,store):
 # Exact source ray depths on pre-existing KLT-survivor validation tracks.
 vals={};model.eval();baseline.eval();yy,xx=np.mgrid[:96,:128].astype(np.float32)
 with torch.no_grad():
  for rec in records:
   a=store.get(rec);tracks=json.loads((GEO/(rec['id']+'.json')).read_text());assert len(tracks)==len(a['gray']);cls=rec.get('setting_class') or 'unknown';vals.setdefault(cls,{'point_log':[],'base_log':[],'target':[]})
   for j,t in enumerate(tracks):
    p=np.asarray(t['p'],np.float32).reshape(-1,2);z=np.asarray(t['depth'],np.float32);valid=np.isfinite(z)&(z>.1)&(z<100)&np.isfinite(p).all(1)&(p[:,0]>=0)&(p[:,0]<127)&(p[:,1]>=0)&(p[:,1]<95);p=p[valid];z=z[valid]
    if not len(p):continue
    K=core._K_for_frame(a,j);im=a['gray'][j].astype(np.float32)/255.;x=torch.from_numpy(np.stack((im,(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1]))[None]);pt=torch.from_numpy(p[None]);vals[cls]['point_log'].extend(model(x,pt)[0].tolist());vals[cls]['base_log'].extend(baseline(x,pt)[0].tolist());vals[cls]['target'].extend(z.tolist())
 result={};allvals={'point_log':[],'base_log':[],'target':[]}
 for cls,v in vals.items():
  for k in allvals:allvals[k].extend(v[k])
  result[cls]=metrics(v)
 result['all']=metrics(allvals);model.train();return result

def metrics(v):
 z=np.asarray(v['target']);out={'points':len(z)}
 for key in ('point_log','base_log'):
  p=np.exp(np.asarray(v[key]));err=np.log(p/z);out[key]={'median_abs_log':float(np.median(np.abs(err))) if len(z) else None,'median_abs_rel':float(np.median(np.abs(p-z)/z)) if len(z) else None,'median_abs_m':float(np.median(np.abs(p-z))) if len(z) else None}
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=600);ap.add_argument('--batch',type=int,default=8);ap.add_argument('--validate-every',type=int,default=100);ap.add_argument('--resume',action='store_true');a=ap.parse_args();out=HERE/'artifacts';out.mkdir(exist_ok=True);status=out/'status.json';t0=time.time();m=core.read_manifest({'data_root':str(DEPTH),'config_path':str(DEPTH/'config.json'),'stage_manifests':{'expanded':str(DEPTH/'dataset_manifest_expanded.json')}},'expanded');frozen=json.loads((GEO/'frozen_manifest.json').read_text());assert {r['asset_key'] for r in m['val']}=={r['asset_key'] for r in frozen['val']};assert len(m['train'])==512 and len(m['val'])==8
 baseck=DEPTH/'artifacts/expanded/checkpoint_best.pt';ck=torch.load(baseck,map_location='cpu',weights_only=False);assert ck['manifest_sha256']==m['manifest_sha256'];basehash=sha(baseck);torch.manual_seed(116);model=PointNet();model.backbone.load_state_dict(ck['model']);baseline=PointNet();baseline.backbone.load_state_dict(ck['model']);baseline.eval();opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001);step=0;best=float('inf');trainstore=core.ShardStore(12);valstore=core.ShardStore(8);train=m['train'];val=m['val'];counts=[int(r['sample_count']) for r in train];refs=np.array([(i,j) for i,n in enumerate(counts) for j in range(n)],np.int32);manifest_hash=m['manifest_sha256']
 if a.resume and (out/'last.pt').exists():
  s=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
  if s['manifest_sha256']!=manifest_hash or s['base_sha256']!=basehash or s['batch']!=a.batch:raise RuntimeError('resume provenance mismatch')
  model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);step=s['step'];best=s['best'];torch.set_rng_state(s['torch_rng'])
 def checkpoint(name):save(out/name,{'model':model.state_dict(),'optimizer':opt.state_dict(),'step':step,'best':best,'manifest_sha256':manifest_hash,'base_sha256':basehash,'batch':a.batch,'torch_rng':torch.get_rng_state(),'model_source_sha256':sha(__file__),'backbone_sha256':sha(HERE/'backbone.py')})
 def status_write(state,**kwargs):js(status,{'status':state,'step':step,'max_steps':a.steps,'batch':a.batch,'device':'cpu','threads':4,'manifest_sha256':manifest_hash,'baseline_sha256':basehash,'elapsed_s':time.time()-t0,**kwargs})
 status_write('running',phase='initializing'); print('train',len(train),'val',len(val),'steps',a.steps,flush=True)
 while step<a.steps and not STOP:
  batches_per_epoch=(len(refs)+a.batch-1)//a.batch;epoch=step//batches_per_epoch;index=step%batches_per_epoch;order=core.epoch_order(refs,len(train),116,epoch,block_flights=8);batchrefs=order[index*a.batch:(index+1)*a.batch];x,p,z,mask=batch(trainstore,train,batchrefs);opt.zero_grad(set_to_none=True);pred=model(x,p);err=pred-torch.log(z);loss=(F.smooth_l1_loss(err,torch.zeros_like(err),beta=.1,reduction='none')*mask).sum()/mask.sum().clamp_min(1);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();step+=1
  if step%10==0:status_write('running',phase='training',loss=float(loss.detach()),valid_points=int(mask.sum()));print('step',step,'loss',round(float(loss.detach()),5),'valid',int(mask.sum()),flush=True)
  if step%50==0:checkpoint('last.pt')
  if step%a.validate_every==0 or step==a.steps:
   status_write('running',phase='validation');v=run_eval(model,baseline,val,valstore);score=v['all']['point_log']['median_abs_log'];js(out/f'validation_{step:06d}.json',{'step':step,'metrics':v,'selection':'VAL8 exact source-track rays; validation used for depth selection'});print('validation',step,json.dumps(v['all']),flush=True)
   if score is not None and score<best:best=score;checkpoint('best.pt')
   checkpoint('last.pt');status_write('running',phase='training',last_validation_step=step,validation=v['all'],best=best)
 checkpoint('last.pt');status_write('paused' if STOP else 'complete',best=best)
if __name__=='__main__':
 try:main()
 except Exception as exc:
  (HERE/'artifacts').mkdir(exist_ok=True);js(HERE/'artifacts/status.json',{'status':'failed','error':repr(exc),'traceback':traceback.format_exc()});raise
