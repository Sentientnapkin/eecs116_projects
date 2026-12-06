#!/usr/bin/env python3
"""CPU lightweight 64x48 point-depth student, using same sparse dataset/eval."""
import argparse,json,signal,time,traceback
from pathlib import Path
import numpy as np,torch
import torch.nn as nn,torch.nn.functional as F
import train as shared
HERE=Path(__file__).resolve().parent;ROOT=shared.ROOT;DEPTH=shared.DEPTH;GEO=shared.GEO;core=shared.core

class CompactPointNet(nn.Module):
 def __init__(self):
  super().__init__();self.encoder=nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,12,3,stride=2,padding=1),nn.SiLU(),nn.Conv2d(12,16,3,stride=2,padding=1),nn.SiLU(),nn.Conv2d(16,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU());self.head=nn.Sequential(nn.Linear(27,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
 def forward(self,x,xy):
  half=F.avg_pool2d(x,2);f=self.encoder(half);grid=xy.clone();grid[:,:,0]=(grid[:,:,0]+.5)*2/128-1;grid[:,:,1]=(grid[:,:,1]+.5)*2/96-1;grid=grid[:,None,:,:];feat=F.grid_sample(f,grid,mode='bilinear',align_corners=False,padding_mode='border')[:,:,0,:].transpose(1,2);local=F.grid_sample(x,grid,mode='bilinear',align_corners=False,padding_mode='border')[:,:,0,:].transpose(1,2);raw=self.head(torch.cat((feat,local),dim=2))[:,:,0];return np.log(.1)+(np.log(100)-np.log(.1))*torch.sigmoid(raw)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=1200);ap.add_argument('--batch',type=int,default=8);ap.add_argument('--validate-every',type=int,default=100);ap.add_argument('--resume',action='store_true');a=ap.parse_args();out=HERE/'artifacts_compact';out.mkdir(exist_ok=True);t0=time.time();m=core.read_manifest({'data_root':str(DEPTH),'config_path':str(DEPTH/'config.json'),'stage_manifests':{'expanded':str(DEPTH/'dataset_manifest_expanded.json')}},'expanded');frozen=json.loads((GEO/'frozen_manifest.json').read_text());assert {r['asset_key'] for r in m['val']}=={r['asset_key'] for r in frozen['val']};assert len(m['train'])==512 and len(m['val'])==8
 baseck=DEPTH/'artifacts/expanded/checkpoint_best.pt';ck=torch.load(baseck,map_location='cpu',weights_only=False);assert ck['manifest_sha256']==m['manifest_sha256'];basehash=shared.sha(baseck);torch.manual_seed(116);model=CompactPointNet();baseline=shared.PointNet();baseline.backbone.load_state_dict(ck['model']);baseline.eval();opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);step=0;best=float('inf');trainstore=core.ShardStore(12);valstore=core.ShardStore(8);train=m['train'];val=m['val'];refs=np.array([(i,j) for i,r in enumerate(train) for j in range(int(r['sample_count']))],np.int32);mh=m['manifest_sha256']
 if a.resume and (out/'last.pt').exists():
  s=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
  if s['manifest_sha256']!=mh or s['base_sha256']!=basehash or s['batch']!=a.batch:raise RuntimeError('resume provenance mismatch')
  model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);step=s['step'];best=s['best'];torch.set_rng_state(s['torch_rng'])
 def checkpoint(name):shared.save(out/name,{'model':model.state_dict(),'optimizer':opt.state_dict(),'step':step,'best':best,'manifest_sha256':mh,'base_sha256':basehash,'batch':a.batch,'torch_rng':torch.get_rng_state(),'model_source_sha256':shared.sha(__file__),'shared_source_sha256':shared.sha(HERE/'train.py')})
 def status(state,**kwargs):shared.js(out/'status.json',{'status':state,'step':step,'max_steps':a.steps,'batch':a.batch,'device':'cpu','threads':4,'manifest_sha256':mh,'baseline_sha256':basehash,'parameters':sum(p.numel() for p in model.parameters()),'elapsed_s':time.time()-t0,**kwargs})
 status('running',phase='initializing');print('train',len(train),'val',len(val),'parameters',sum(p.numel() for p in model.parameters()),flush=True)
 while step<a.steps and not shared.STOP:
  bpe=(len(refs)+a.batch-1)//a.batch;epoch=step//bpe;index=step%bpe;order=core.epoch_order(refs,len(train),116,epoch,block_flights=8);x,p,z,mask=shared.batch(trainstore,train,order[index*a.batch:(index+1)*a.batch]);opt.zero_grad(set_to_none=True);pred=model(x,p);err=pred-torch.log(z);loss=(F.smooth_l1_loss(err,torch.zeros_like(err),beta=.1,reduction='none')*mask).sum()/mask.sum().clamp_min(1);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();step+=1
  if step%10==0:status('running',phase='training',loss=float(loss.detach()),valid_points=int(mask.sum()));print('step',step,'loss',round(float(loss.detach()),5),'valid',int(mask.sum()),flush=True)
  if step%50==0:checkpoint('last.pt')
  if step%a.validate_every==0 or step==a.steps:
   status('running',phase='validation');v=shared.run_eval(model,baseline,val,valstore);score=v['all']['point_log']['median_abs_log'];shared.js(out/f'validation_{step:06d}.json',{'step':step,'metrics':v,'selection':'VAL8 exact source-track rays; validation used for depth selection'});print('validation',step,json.dumps(v['all']),flush=True)
   if score is not None and score<best:best=score;checkpoint('best.pt')
   checkpoint('last.pt');status('running',phase='training',last_validation_step=step,validation=v['all'],best=best)
 checkpoint('last.pt');status('paused' if shared.STOP else 'complete',best=best)
if __name__=='__main__':
 try:main()
 except Exception as exc:
  (HERE/'artifacts_compact').mkdir(exist_ok=True);shared.js(HERE/'artifacts_compact/status.json',{'status':'failed','error':repr(exc),'traceback':traceback.format_exc()});raise
