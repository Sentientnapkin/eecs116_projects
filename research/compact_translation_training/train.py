#!/usr/bin/env python3
"""Bounded, resumable training of the compact translation measurement head."""
import argparse
import json, os, signal, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parent
sys.path[:0]=[str(RESEARCH/'stage2_translation_512'),str(RESEARCH/'compact_measurement_cnn')]
import training as tr
from model import MeasurementCNN

DATA=RESEARCH/'stage2_translation_512'
OUT=HERE/'artifacts'
MANIFEST=DATA/'data_manifest.json'
SOURCE=DATA/'artifacts/checkpoint_best.pt'
SEED=116; BATCH=128; EPOCHS=3; MAX_SECONDS=3600; CHECKPOINT_STEPS=100
stop=False
def handle(*_):
 global stop
 stop=True
signal.signal(signal.SIGTERM,handle); signal.signal(signal.SIGINT,handle)
def digest(p): return tr.sha256(p)
def write_json(p,x): tr.atomic_json(p,x)
def save(p,x): tr.atomic_torch_save(torch,p,x)
def main(args):
 global OUT
 OUT=args.output.resolve(); OUT.mkdir(parents=True,exist_ok=True)
 device=args.device; batch=args.batch_size; epochs=args.epochs; max_seconds=args.max_seconds
 torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.manual_seed(SEED)
 manifest_path=args.manifest.resolve()
 _,_,train=tr.read_manifest(DATA,'train',manifest_path); _,_,val=tr.read_manifest(DATA,'val',manifest_path)
 old=json.loads((RESEARCH/'stage2_translation_intermediate/data_manifest.json').read_text())['data_shards']
 original=json.loads(MANIFEST.read_text())['data_shards']
 assert len(train)>=512 and len({r['id'] for r in train})==len(train)
 assert {r['id'] for r in original['train']} <= {r['id'] for r in train}
 assert len(val)==24 and {r['id'] for r in val}=={r['id'] for r in old['val']}
 assert not ({r['id'] for r in train}&{r['id'] for r in val})
 source=torch.load(SOURCE,map_location='cpu',weights_only=False)
 mh=digest(manifest_path)
 if source['manifest_sha256']!=digest(MANIFEST): raise RuntimeError('normalization source manifest hash mismatch')
 norm=source['normalization']; del source
 provenance={'manifest_path':str(manifest_path),'manifest_sha256':mh,'normalization_source':str(SOURCE),'normalization_source_sha256':digest(SOURCE),'normalization_fitted_on':'512 train flights only','normalization':{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in norm.items()},'preprocessing_source':str(DATA/'training.py'),'preprocessing_sha256':digest(DATA/'training.py'),'model_source':str(RESEARCH/'compact_measurement_cnn/model.py'),'model_sha256':digest(RESEARCH/'compact_measurement_cnn/model.py'),'train_flights':len(train),'validation_flights':24,'test_accessed':False,'output_units':'normalized body displacement; multiply by label_std and add label_mean for meters'}
 if args.warm_start:
  provenance.update(warm_start=str(args.warm_start.resolve()),warm_start_sha256=digest(args.warm_start))
 write_json(OUT/'provenance.json',provenance)
 store=tr.ShardStore(8); store.require_gyro_prefix=True
 refs=tr.reference_order(train,'train',SEED); vrefs=tr.reference_order(val,'val',SEED)
 model=MeasurementCNN('translation').to(device); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
 epoch=0; offset=0; steps=0; best=None; best_epoch=None; loss_sum=0.; batches=0
 checkpoint=OUT/'checkpoint_last.pt'
 if checkpoint.exists():
  ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
  if (ck['manifest_sha256']!=mh or ck['preprocessing_sha256']!=provenance['preprocessing_sha256']
      or ck['model_sha256']!=provenance['model_sha256'] or ck.get('batch_size',BATCH)!=batch
      or ck.get('device','cpu')!=device): raise RuntimeError('resume provenance mismatch')
  model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); torch.set_rng_state(ck['torch_rng_state'])
  epoch,offset,steps,best,best_epoch,loss_sum,batches=(ck[k] for k in ('epoch','offset','steps','best','best_epoch','loss_sum','batches'))
 elif args.warm_start:
  model.load_state_dict(torch.load(args.warm_start,map_location='cpu',weights_only=True))
 start=time.monotonic()
 def persist(status,metrics=None):
  ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'torch_rng_state':torch.get_rng_state(),'epoch':epoch,'offset':offset,'steps':steps,'best':best,'best_epoch':best_epoch,'loss_sum':loss_sum,'batches':batches,'manifest_sha256':mh,'preprocessing_sha256':provenance['preprocessing_sha256'],'model_sha256':provenance['model_sha256'],'normalization':norm,'batch_size':batch,'device':device}
  save(checkpoint,ck); save(OUT/'weights_last.pt',model.state_dict())
  write_json(OUT/'status.json',{'status':status,'pid':os.getpid(),'epoch_index':epoch,'next_sample_offset':offset,'steps':steps,'examples_per_epoch':len(refs),'best_val_k5_m':best,'best_epoch':best_epoch,'latest_validation':metrics,'elapsed_this_invocation_s':round(time.monotonic()-start,1),'max_seconds_per_invocation':max_seconds,'epochs_target':epochs,'train_flights':len(train),'train_examples':len(refs),'val_examples':len(vrefs),'device':device,'test_accessed':False})
 metrics=None; persist('running')
 while epoch<epochs:
  order=tr.epoch_order(refs,len(train),SEED,epoch)
  model.train()
  while offset<len(order):
   rb=order[offset:offset+batch]
   x,a,y=tr.make_batch(torch,store,train,rb,norm,device)
   opt.zero_grad(set_to_none=True); pred=model(x,a); loss=F.smooth_l1_loss(pred,y)
   if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
   loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
   offset+=len(rb); steps+=1; loss_sum+=float(loss); batches+=1
   if steps%CHECKPOINT_STEPS==0: persist('running')
   if stop or time.monotonic()-start>=max_seconds:
    persist('interrupted_resumable' if stop else 'time_limit_resumable'); return
  metrics=tr.evaluate(torch,model,val,vrefs,store,norm,device,batch,'val')
  score=metrics['flight_weighted_K5_error_norm_mean_m']
  metrics['epoch']=epoch+1; metrics['train_loss']=loss_sum/max(batches,1)
  write_json(OUT/f'validation_epoch_{epoch+1:03}.json',metrics)
  if best is None or score<best:
   best=score; best_epoch=epoch+1; save(OUT/'weights_best.pt',model.state_dict())
  epoch+=1; offset=0; loss_sum=0.; batches=0; persist('running',metrics)
 persist('completed',metrics)
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--manifest',type=Path,default=MANIFEST)
 parser.add_argument('--output',type=Path,default=OUT)
 parser.add_argument('--warm-start',type=Path)
 parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
 parser.add_argument('--epochs',type=int,default=EPOCHS)
 parser.add_argument('--batch-size',type=int,default=BATCH)
 parser.add_argument('--max-seconds',type=int,default=MAX_SECONDS)
 args=parser.parse_args()
 if min(args.batch_size,args.epochs,args.max_seconds)<1: parser.error('expected positive training limits')
 try: main(args)
 except BaseException as e:
  write_json(OUT/'failure.json',{'pid':os.getpid(),'error':repr(e),'time':time.time()}); raise
