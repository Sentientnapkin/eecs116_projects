"""Bounded, resumable offline residual pilot. Manifest: {train:[paths], val:[paths]}."""
import argparse, importlib.util, json, multiprocessing, random, shutil, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from core import FlightDataset, HORIZONS, train_stats, multihorizon_loss, error_ref, horizon_errors


def _safe_workers(requested):
    # Multiprocessing semaphores may use /dev/shm regardless of available space.
    return 0

def load_model(path, kind, dim, track_dim, track_budget, hidden_dim, uncertainty=False, per_axis=False, max_residual_m=None, pool_max=False):
    spec=importlib.util.spec_from_file_location('pilot_model',path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    kw={'predict_uncertainty':True} if uncertainty else {}
    if kind in ('mlp','mixture','set','gru','tcn') and max_residual_m is not None: kw['max_residual_m']=max_residual_m
    if kind == 'set' and pool_max: kw['pool_max']=True
    if kind == 'mixture':
        if per_axis: kw['per_axis']=True
        if max_residual_m is not None: kw['max_residual_m']=max_residual_m
    if kind in ('set','gru','tcn','image'): return mod.build_model(kind,dim,track_dim=track_dim,track_budget=track_budget,hidden_dim=hidden_dim,**kw)
    if kind == 'mlp': kw['hidden'] = hidden_dim
    return mod.build_model(kind,dim,**kw)

def predict(model,b):
    import inspect
    params=inspect.signature(model.forward).parameters
    args={k:b[k] for k in ('global_features','prior_body_m','prior_mask','global_mask','tracks','track_mask','images','reset_mask') if k in b and k in params}
    out=model(**args)
    if isinstance(out,dict): return out['residual'],out.get('log_scale')
    if isinstance(out,tuple): return out[0],out[1] if len(out)>1 and out[1] is not None and out[1].shape==out[0].shape else None
    return out,None

def evaluate(model, loader, device):
    values={str(h):[] for h in (.25,.5,1.,2.,5.,10.,20.)}; errors=[]; directions=[]; nll=[]; coverage=[]
    model.eval()
    with torch.no_grad():
        for batch in loader:
            b={k:v.to(device) for k,v in batch.items()}; pred,log=predict(model,b); err=error_ref(b,pred)
            errors.append(err.cpu()); truth=b['gt_delta_ref_m']; estimate=truth+err; denom=torch.linalg.vector_norm(truth,dim=-1)*torch.linalg.vector_norm(estimate,dim=-1); valid=denom>1e-10; angles=torch.acos(((truth*estimate).sum(-1)/denom.clamp_min(1e-10)).clamp(-1,1)); directions.extend(angles[valid].cpu().tolist())
            for h in values:
                v=horizon_errors(b,err,float(h)); values[h].extend(torch.linalg.vector_norm(v,dim=-1).cpu().tolist())
            if log is not None:
                # Body-frame diagonal uncertainty compared in body coordinates.
                target=torch.matmul(b['R_anchor_to_ref'].transpose(-1,-2),b['gt_delta_ref_m'].unsqueeze(-1)).squeeze(-1)-b['prior_body_m'][...,0,:]
                s=log.clamp(-7,3).exp(); d=(pred-target)/s
                nll.append((.5*d.square()+s.log()).mean().item()); coverage.append((d.abs()<=1.96).float().mean().item())
    e=torch.cat(errors).numpy(); flat=e.reshape(-1,3); norm=np.linalg.norm(flat,axis=1)
    flight_bias=e.sum(axis=1)
    corr=[]
    for x in e:
        x=x-x.mean(axis=0); denom=np.sum(x*x); corr.append(float(np.sum(x[:-1]*x[1:])/denom) if denom else 0.)
    # Frequency power below 0.1 cycles/sample; per sequence, normalized by length.
    power=np.abs(np.fft.rfft(e-e.mean(axis=1,keepdims=True),axis=1))**2/e.shape[1]
    report={'horizon_mean_m':{h:(float(np.mean(v)) if v else None) for h,v in values.items()},'horizon_count':{h:len(v) for h,v in values.items()},'endpoint_mean_m':float(norm.mean()),'direction_mean_degrees':float(np.degrees(np.mean(directions))) if directions else None,'horizontal_mean_m':float(np.linalg.norm(flat[:,:2],axis=1).mean()),'vertical_abs_mean_m':float(np.abs(flat[:,2]).mean()),'sequence_signed_bias_mean_m':flight_bias.mean(axis=0).tolist(),'lag1_autocorrelation':float(np.mean(corr)),'low_frequency_power':float(power[:,1:max(2,int(power.shape[1]*.2)),:].mean()),'uncertainty_nll':float(np.mean(nll)) if nll else None,'coverage_95':float(np.mean(coverage)) if coverage else None}
    return report

def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--model-file',required=True); p.add_argument('--kind',required=True); p.add_argument('--out',required=True); p.add_argument('--epochs',type=int,default=5); p.add_argument('--sequence-length',type=int,default=80); p.add_argument('--stride',type=int,default=None); p.add_argument('--horizons',default=None); p.add_argument('--bias-weight',type=float,default=0.0); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--workers',type=int,default=0); p.add_argument('--track-budget',type=int,default=16); p.add_argument('--hidden-dim',type=int,default=32); p.add_argument('--lr',type=float,default=.001); p.add_argument('--weight-decay',type=float,default=0.0); p.add_argument('--cosine',action='store_true'); p.add_argument('--device',default='cpu'); p.add_argument('--uncertainty',action='store_true'); p.add_argument('--per-axis',action='store_true'); p.add_argument('--max-residual-m',type=float,default=None); p.add_argument('--resume',action='store_true'); p.add_argument('--seed',type=int,default=42); p.add_argument('--empirical-scales',action='store_true'); p.add_argument('--pool-max',action='store_true'); p.add_argument('--track-root'); args=p.parse_args()
    horizons=tuple(float(x) for x in args.horizons.split(',')) if args.horizons else HORIZONS
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    manifest_path=Path(args.manifest).resolve(); manifest=json.loads(manifest_path.read_text()); base=manifest_path.parent
    paths=lambda split:[str((base/entry).resolve()) for entry in manifest[split]]
    train,val=paths('train'),paths('val90' if 'val90' in manifest else 'val')
    if set(train)&set(val): raise ValueError('train/val shard overlap')
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); checkpoint=out/'checkpoint.pt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=False) if args.resume else None
    schema_path=manifest_path.parent/'v3_features.json'
    feature_names=[x['name'] for x in json.loads(schema_path.read_text())['global_features']] if schema_path.exists() else None
    stats=state['stats'] if state else train_stats(train)
    train_ds=FlightDataset(train,stats,args.sequence_length,stride=args.stride,track_root=args.track_root if args.kind=='set' else None); val_ds=FlightDataset(val,stats,args.sequence_length,track_root=args.track_root if args.kind=='set' else None)
    sample=train_ds[0]; model=load_model(args.model_file,args.kind,sample['global_features'].shape[-1],sample['tracks'].shape[-1] if 'tracks' in sample else 0,args.track_budget,args.hidden_dim,args.uncertainty,args.per_axis,args.max_residual_m,args.pool_max).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay) if args.weight_decay>0 else torch.optim.Adam(model.parameters(),lr=args.lr)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max(args.epochs,1), eta_min=1e-5) if args.cosine else None
    start=0; best_score=state.get('best_score',float('inf')) if state else float('inf')
    if state:
        if state['manifest'] != manifest or state['kind'] != args.kind: raise ValueError('checkpoint configuration mismatch')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); start=state['epoch']; torch.set_rng_state(state['torch_rng']); np.random.set_state(state['numpy_rng']); random.setstate(state['python_rng'])
        if scheduler is not None and state.get('scheduler'): scheduler.load_state_dict(state['scheduler'])
        if torch.cuda.is_available() and state.get('cuda_rng') is not None: torch.cuda.set_rng_state_all(state['cuda_rng'])
    workers=_safe_workers(args.workers)
    if workers != args.workers:
        print(f'falling back to workers={workers} due to /dev/shm limit',flush=True)
    train_loader=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=workers); val_loader=DataLoader(val_ds,batch_size=args.batch_size,num_workers=workers)
    scales=state.get('horizon_scales') if state else None
    if args.empirical_scales and scales is None:
        sums={str(h):0. for h in horizons}; counts={str(h):0 for h in horizons}
        for batch in DataLoader(train_ds,batch_size=args.batch_size,num_workers=0):
            zero=torch.zeros_like(batch['gt_delta_ref_m']); err=error_ref(batch,zero)
            for h in horizons:
                v=horizon_errors(batch,err,h); sums[str(h)]+=float(v.square().sum()); counts[str(h)]+=v.numel()
        if any(not n for n in counts.values()): raise ValueError(f'no training samples for horizons: {counts}')
        scales={k:max((sums[k]/counts[k])**.5,1e-6) for k in sums}
        print('ZERO training horizon scales:',scales,flush=True)
    for epoch in range(start,args.epochs):
        model.train(); losses=[]
        for batch in train_loader:
            b={k:v.to(args.device) for k,v in batch.items()}; optimizer.zero_grad(); pred,log=predict(model,b); loss,_=multihorizon_loss(b,pred,horizons=horizons,bias_weight=args.bias_weight,horizon_scales=scales)
            if log is not None:
                target=torch.matmul(b['R_anchor_to_ref'].transpose(-1,-2),b['gt_delta_ref_m'].unsqueeze(-1)).squeeze(-1)-b['prior_body_m'][...,0,:]; s=log.clamp(-7,3); loss=loss+.01*(.5*((pred-target)/s.exp()).square()+s).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step(); losses.append(loss.item())
        if scheduler is not None: scheduler.step()
        report=evaluate(model,val_loader,args.device); report.update(epoch=epoch+1,train_loss=float(np.mean(losses)),model_kind=args.kind,adaptation_proxy=(args.kind=='filter_adaptation'),train_sequences=len(train_ds),val_sequences=len(val_ds)); (out/'metrics.json').write_text(json.dumps(report,indent=2))
        ckpt={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'stats':stats,'epoch':epoch+1,'kind':args.kind,'manifest':manifest,'args':vars(args),'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,'scheduler':scheduler.state_dict() if scheduler else None,'horizon_scales':scales,'feature_names':feature_names}
        hm=report['horizon_mean_m']; vals=[hm[k] for k in ('5.0','10.0','20.0') if hm.get(k) is not None]
        score=float(np.mean(vals)) if vals else float('inf')
        if score<best_score:
            best_score=score; torch.save(ckpt,out/'best.tmp'); (out/'best.tmp').replace(out/'best_checkpoint.pt')
        print(json.dumps(report),flush=True)
if __name__=='__main__': main()
