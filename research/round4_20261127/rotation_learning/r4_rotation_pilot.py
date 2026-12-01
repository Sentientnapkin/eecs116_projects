#!/usr/bin/env python3
"""Finite standalone gyro-relative-rotation residual pilot; no VIO/filter state."""
import argparse, hashlib, json, math, os, random, sys, time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path('/data/backups/rganapa/Sebastian')
GEN3=ROOT/'gen3'
CACHE=GEN3/'agents/net/cache'
LABEL_ROOT=Path('/data/backups/rganapa/Sebastian/tmp/r4_rotation_labels_128')
TRAIN_MANIFEST=LABEL_ROOT/'train_manifest.json'
VAL_DIR=LABEL_ROOT/'val'
VAL_MANIFEST=VAL_DIR/'val_manifest.json'
DEFAULT_OUT=Path('/data/backups/rganapa/Sebastian/tmp/r4_rotation_pilot')
SEED=116042
BATCH=512
EPOCHS=25
MAX_GLOBAL_STEPS=2500
MAX_STEPS_PER_ARM=1250
MAX_DELTA_RAD=math.radians(5.)

def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n');os.replace(tmp,path)

def so3_exp(v):
    v=np.asarray(v,dtype=np.float64); t=np.linalg.norm(v,axis=-1)
    flat=v.reshape(-1,3); out=np.empty((len(flat),3,3),np.float64)
    for i,(w,th) in enumerate(zip(flat,t.reshape(-1))):
        if th<1e-10: out[i]=np.eye(3)+skew(w)
        else:
            K=skew(w/th);out[i]=np.eye(3)+np.sin(th)*K+(1-np.cos(th))*(K@K)
    return out.reshape(v.shape[:-1]+(3,3)).astype(np.float32)

def skew(w):
    x,y,z=w;return np.array([[0,-z,y],[z,0,-x],[-y,x,0]],np.float64)

def so3_log(R):
    R=np.asarray(R,dtype=np.float64);flat=R.reshape(-1,3,3);out=np.empty((len(flat),3),np.float64)
    for i,M in enumerate(flat):
        c=np.clip((np.trace(M)-1.)*.5,-1.,1.);th=np.arccos(c)
        vee=np.array([M[2,1]-M[1,2],M[0,2]-M[2,0],M[1,0]-M[0,1]])
        if th<1e-7: out[i]=.5*vee
        elif np.pi-th<1e-5:
            vals,vecs=np.linalg.eigh((M+np.eye(3))*.5);axis=vecs[:,np.argmax(vals)];out[i]=th*axis
        else: out[i]=th/(2*np.sin(th))*vee
    return out.reshape(R.shape[:-2]+(3,)).astype(np.float32)

def scene_key(d):
    if d.get('glb'):return 'glb:'+Path(d['glb']).name
    return str(d.get('catalog',''))+':'+str(d.get('scene',''))

def read_cache_and_label(eid, split, label_dir, frame_base):
    cp=CACHE/split/(eid+'.npz');lp=label_dir/(eid+'.npz')
    if not cp.is_file() or not lp.is_file():raise FileNotFoundError(f'{eid}: missing cache or label')
    with np.load(cp) as c, np.load(lp) as l:
        req=('frames0','Rcum0','Vint0','K','Tbc','fmean0','gmean0')
        if any(k not in c for k in req):raise ValueError(f'{eid}: missing input fields')
        aa=l['anchor_a'].astype(np.int64);bb=l['anchor_b'].astype(np.int64);Rgt=l['R_gt'].astype(np.float32)
        ta=l['times_a'].astype(np.float64);tb=l['times_b'].astype(np.float64)
        assert len(aa)==len(bb)==len(Rgt)==239,(eid,len(aa),len(bb),len(Rgt))
        assert np.array_equal(bb,aa+5),(eid,aa[:3],bb[:3])
        assert np.max(np.abs((tb-ta)-.25))<2e-5,(eid,float(np.max(np.abs(tb-ta-.25))))
        assert np.max(aa//5)<len(c['frames0']) and np.max(bb//5)<len(c['frames0'])
        Rcum=c['Rcum0'].astype(np.float32);Rbc=c['Tbc'][:3,:3].astype(np.float32)
        ai,bi=aa//5,bb//5
        Rrel_body=np.einsum('nji,njk->nik',Rcum[ai],Rcum[bi])
        Rgyro=np.einsum('ij,njk,kl->nil',Rbc.T,Rrel_body,Rbc).astype(np.float32)
        Rres=np.einsum('nji,njk->nik',Rgyro,Rgt)
        y=so3_log(Rres)
        # All IMU vectors are measured inputs. Express endpoint b vectors in
        # camera-a tangent coordinates using the measured gyro rotation.
        f=c['fmean0'].astype(np.float32);g=c['gmean0'].astype(np.float32);v=c['Vint0'].astype(np.float32)
        fca=(Rbc.T@f.T).T;gca=(Rbc.T@g.T).T
        fb=np.einsum('nij,nj->ni',Rgyro,(Rbc.T@f[bi].T).T)
        gb=np.einsum('nij,nj->ni',Rgyro,(Rbc.T@g[bi].T).T)
        dvi=(v[bi]-v[ai]);dv_body=np.einsum('nji,nj->ni',Rcum[ai],dvi)
        dvca=(Rbc.T@dv_body.T).T
        gyrovec=so3_log(Rgyro)
        dt=(tb-ta).astype(np.float32)[:,None]
        fx=np.full((len(aa),1),float(c['K'][0])/100.,np.float32)
        feat=np.concatenate([gyrovec,fca[ai],gca[ai],fb,gb,dvca,dt,fx],axis=1).astype(np.float32)
        # Prevent labels/GT from entering the feature path; only copies of cache
        # inputs and anchor indices are returned separately from target arrays.
        frames=c['frames0'].copy()
        frame_idx=np.stack([frame_base+ai,frame_base+bi],axis=1).astype(np.int64)
        rec={'id':eid,'Rgyro':Rgyro,'Rgt':Rgt,'target':y,'features':feat,'frame_idx':frame_idx,
             'times_a':ta,'times_b':tb,'class':None,'scene_key':None,'frame_count':len(frames)}
    return frames,rec

def load_split(ids, split, label_dir, metadata):
    frame_arrays=[];records=[];base=0
    for eid in ids:
        frames,rec=read_cache_and_label(eid,split,label_dir,base)
        rec['class']=metadata[eid].get('setting_class');rec['scene_key']=scene_key(metadata[eid])
        frame_arrays.append(frames);records.append(rec);base+=len(frames)
    frame_data=np.concatenate(frame_arrays,axis=0)
    return frame_data,records

def flat_records(records):
    return {k:np.concatenate([r[k] for r in records],axis=0) for k in ('Rgyro','Rgt','target','features','frame_idx')}

def verify_inputs(out):
    tr=json.loads(TRAIN_MANIFEST.read_text());vm=json.loads(VAL_MANIFEST.read_text())
    tmeta={json.loads(s)['id']:json.loads(s) for s in (CACHE/'train_meta.jsonl').open()}
    tids=sorted(tr['records']);vids=[x['id'] for x in vm['records']]
    if len(tids)!=128 or len(vids)!=24:raise ValueError((len(tids),len(vids)))
    if any(not r['proxy_key_disjoint_from_train'] for r in vm['records']):raise ValueError('val contains proxy-key overlap with train labels')
    overlap=set(tids)&set(vids)
    if overlap:raise ValueError(f'train/val episode overlap: {sorted(overlap)[:5]}')
    # Scene disjointness recomputed from source metadata, not trusted from labels.
    train_scenes={scene_key(tmeta[i]) for i in tids}
    val_scenes={r['id']:r['scene_key'] for r in vm['records']}
    overlapping=[i for i,k in val_scenes.items() if k in train_scenes]
    if overlapping:raise ValueError(f'val physical scene overlap: {overlapping[:5]}')
    if vm['proxy_disjoint_unique_scenes']!={'forest':2,'room':8,'warehouse':2}:
        raise ValueError('unexpected proxy-disjoint val coverage '+str(vm['proxy_disjoint_unique_scenes']))
    # Explicit geometry/Tbc/parity check on first train and val episode.
    for eid,sp,ld in ((tids[0],'train',LABEL_ROOT/'train'),(vids[0],'val',VAL_DIR)):
        c=np.load(CACHE/sp/(eid+'.npz'));l=np.load(ld/(eid+'.npz'))
        if not np.array_equal(l['anchor_b'],l['anchor_a']+5):raise ValueError('raw-index label shift '+eid)
        if abs(float(l['times_b'][0]-l['times_a'][0])-.25)>2e-5:raise ValueError('bad label dt '+eid)
        if np.max(np.abs(c['Rcum0']@np.swapaxes(c['Rcum0'],1,2)-np.eye(3)))>2e-3:raise ValueError('Rcum non-orthonormal '+eid)
        ai=int(l['anchor_a'][0]//5);bi=int(l['anchor_b'][0]//5);Rbc=c['Tbc'][:3,:3]
        Rbody=c['Rcum0'][ai].T@c['Rcum0'][bi];Rg=Rbc.T@Rbody@Rbc
        residual=so3_log(Rg.T@l['R_gt'][0]);reconstructed=Rg@so3_exp(residual)
        if np.linalg.norm(reconstructed-l['R_gt'][0])>2e-4:raise ValueError('gyro residual reconstructs wrong R_gt '+eid)
    # Dry forward parity: shapes and finite outputs for both arms, no training.
    for has_image in (False,True):
        model=RotationNet(has_image).eval()
        x=torch.zeros(2,2,96,128) if has_image else None
        y=model(x,torch.zeros(2,20))
        if tuple(y.shape)!=(2,3) or not torch.isfinite(y).all():raise ValueError('model forward parity failure')
    ckpt_dir=out/'checkpoints';ckpt_dir.mkdir(parents=True,exist_ok=True)
    probe=ckpt_dir/'.checkpoint_io_preflight.pt';tmp=ckpt_dir/'.checkpoint_io_preflight.pt.tmp'
    torch.save({'probe_tensor':torch.tensor([1.,2.,3.]),'step':7},tmp);os.replace(tmp,probe)
    loaded=torch.load(probe,map_location='cpu',weights_only=False)
    if loaded['step']!=7 or not torch.equal(loaded['probe_tensor'],torch.tensor([1.,2.,3.])):
        raise ValueError('checkpoint write/reload parity failed')
    probe.unlink()
    return {'train_flights':len(tids),'train_pairs':len(tids)*239,'train_class_counts':tr['class_counts'],
        'train_unique_scenes':len(train_scenes),'val_flights':len(vids),'val_pairs':len(vids)*239,
        'val_class_counts':vm['class_counts'],'val_proxy_disjoint_unique_scenes':vm['proxy_disjoint_unique_scenes'],
        'val_train_proxy_key_overlap_flights':0,'val_episode_overlap':0,
        'val_geometric_disjointness_verified':False,'val_scene_key_method':vm['scene_key_method'],
        'anchor_stride_raw_frames':5,'interval_s':.25,
        'input_only_fields':['frames0','Rcum0','Vint0','K','Tbc','fmean0','gmean0'],
        'target_only_field':'R_gt','causal_end':'frame/time anchor b (no later input)',
        'residual_reconstruction':'pass','model_forward_shapes':'IMU [2,3], image+IMU [2,3] finite',
        'atomic_checkpoint_write_reload':'pass'}

class RotationNet(nn.Module):
    def __init__(self,image):
        super().__init__();self.image=image
        if image:
            chs=(16,24,32,48);layers=[];c=2
            for co in chs:
                layers += [nn.Conv2d(c,co,3,2,1,bias=False),nn.BatchNorm2d(co),nn.ReLU(inplace=True)];c=co
            self.cnn=nn.Sequential(*layers);imdim=48*3*4
        else:self.cnn=None;imdim=0
        self.imu=nn.Sequential(nn.Linear(20,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(imdim+64,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,3))
        nn.init.normal_(self.head[-1].weight,mean=0,std=1e-3);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,feat):
        z=[self.imu(feat)]
        if self.cnn is not None:
            x=F.avg_pool2d(x,2);z.append(self.cnn(x).flatten(1))
        return self.head(torch.cat(z,1))*.01  # train head in centiradians, output rad

def metrics(records,pred_by_id,arm):
    all_angles=[];all_err=[];all_raw_err=[];flight_rows=[];scene_data=defaultdict(list);class_data=defaultdict(list)
    for r in records:
        d=pred_by_id[r['id']];Rg=d['Rgyro'];Rgt=d['Rgt'];delta=d['delta'];
        Rpred=np.einsum('nij,njk->nik',Rg,so3_exp(delta))
        ev=np.einsum('nji,njk->nik',Rpred,Rgt);err=so3_log(ev)
        rawerr=so3_log(np.einsum('nji,njk->nik',Rg,Rgt))
        aa=np.degrees(np.arccos(np.clip((np.trace(ev,axis1=1,axis2=2)-1)*.5,-1,1)))
        all_angles.extend(aa.tolist());all_err.append(np.degrees(err));all_raw_err.append(np.degrees(rawerr))
        axes=np.degrees(err)
        bias=np.mean(axes,axis=0);rms=np.sqrt(np.mean(axes**2,axis=0))
        corr=[]
        for j in range(3):
            x=axes[:,j];corr.append(float(np.corrcoef(x[:-1],x[1:])[0,1]) if len(x)>2 and np.std(x[:-1])>1e-9 and np.std(x[1:])>1e-9 else 0.)
        # Compose all consecutive camera-relative rotations over each flight.
        P=np.eye(3,dtype=np.float32);G=np.eye(3,dtype=np.float32)
        for q in range(len(Rpred)):P=P@Rpred[q];G=G@Rgt[q]
        drift=float(np.degrees(np.arccos(np.clip((np.trace(P.T@G)-1)*.5,-1,1))))
        row={'id':r['id'],'class':r['class'],'scene_key':r['scene_key'],'pairs':len(aa),
            'angle_median_deg':float(np.median(aa)),'angle_p90_deg':float(np.quantile(aa,.9)),
            'error_bias_deg_xyz':bias.tolist(),'error_rms_deg_xyz':rms.tolist(),
            'error_lag1_corr_xyz':corr,'integrated_60s_rotation_drift_deg':drift}
        flight_rows.append(row);scene_data[r['scene_key']].append(aa);class_data[r['class']].append(aa)
    z=np.concatenate(all_err,axis=0);rawz=np.concatenate(all_raw_err,axis=0);all_angles=np.asarray(all_angles)
    def corr(a,b):
        if np.std(a)<1e-10 or np.std(b)<1e-10:return 0.
        return float(np.corrcoef(a,b)[0,1])
    C=np.corrcoef(np.concatenate([rawz.T,z.T],axis=0))
    axis_corr=[float(C[i,i+3]) if np.isfinite(C[i,i+3]) else 0. for i in range(3)]
    mag_corr=corr(np.linalg.norm(rawz,axis=1),np.linalg.norm(z,axis=1))
    cosine=np.sum(rawz*z,axis=1)/(np.linalg.norm(rawz,axis=1)*np.linalg.norm(z,axis=1)+1e-9)
    summary={'arm':arm,'flights':len(records),'pairs':int(len(all_angles)),
        'angular_error_deg':{'mean':float(np.mean(all_angles)),'median':float(np.median(all_angles)),
            'p90':float(np.quantile(all_angles,.9)),'max':float(np.max(all_angles))},
        'per_axis_error_bias_deg_xyz':np.mean(z,axis=0).tolist(),
        'per_axis_error_rms_deg_xyz':np.sqrt(np.mean(z*z,axis=0)).tolist(),
        'mean_per_flight_bias_deg_xyz':np.mean([x['error_bias_deg_xyz'] for x in flight_rows],axis=0).tolist(),
        'mean_per_flight_lag1_corr_xyz':np.mean([x['error_lag1_corr_xyz'] for x in flight_rows],axis=0).tolist(),
        'model_error_vs_raw_gyro_error':{'per_axis_pearson_xyz':axis_corr,
            'error_magnitude_pearson':mag_corr,'mean_vector_cosine':float(np.mean(cosine)),
            'n_pairs':int(len(rawz))},
        'integrated_60s_drift_deg':{'mean':float(np.mean([x['integrated_60s_rotation_drift_deg'] for x in flight_rows])),
            'median':float(np.median([x['integrated_60s_rotation_drift_deg'] for x in flight_rows])),
            'p90':float(np.quantile([x['integrated_60s_rotation_drift_deg'] for x in flight_rows],.9))},
        'per_class':{},'per_scene':{},'per_flight':flight_rows}
    for cl,seq in class_data.items():
        x=np.concatenate(seq);summary['per_class'][cl]={'flights':len(seq),'pairs':len(x),'mean_deg':float(np.mean(x)),
          'median_deg':float(np.median(x)),'p90_deg':float(np.quantile(x,.9))}
    for sc,seq in scene_data.items():
        x=np.concatenate(seq);summary['per_scene'][sc]={'flights':sum(1 for r in records if r['scene_key']==sc),
          'pairs':len(x),'mean_deg':float(np.mean(x)),'median_deg':float(np.median(x)),'p90_deg':float(np.quantile(x,.9))}
    return summary

def eval_arm(model,records,flat,frames,device,arm):
    model.eval();out={};idx=torch.as_tensor(flat['frame_idx'],device=device,dtype=torch.long)
    Xf=torch.as_tensor(flat['features'],device=device,dtype=torch.float32);Xim=frames
    preds=[];bs=512
    with torch.no_grad():
        for st in range(0,len(idx),bs):
            en=min(st+bs,len(idx));ii=idx[st:en]
            if model.image:
                x=Xim[ii].float()/255.
                # Per-frame contrast normalization has no labels or future inputs.
                mu=x.mean((-1,-2),keepdim=True);sd=x.std((-1,-2),keepdim=True,unbiased=False)
                x=(x-mu)/(sd+0.02)
                p=model(x,Xf[st:en]).cpu().numpy()
            else:p=model(None,Xf[st:en]).cpu().numpy()
            norm=np.linalg.norm(p,axis=1,keepdims=True);p=p*np.minimum(1.,MAX_DELTA_RAD/np.maximum(norm,1e-12))
            preds.append(p)
    delta=np.concatenate(preds).astype(np.float32);k=0;pred_by_id={}
    for r in records:
        n=len(r['target']);pred_by_id[r['id']]={'delta':delta[k:k+n],'Rgyro':r['Rgyro'],'Rgt':r['Rgt']};k+=n
    return metrics(records,pred_by_id,arm)

def train_arm(arm,image,train_records,train_flat,train_frames,val_records,val_flat,val_frames,device,out,status,global_steps):
    (out/'checkpoints').mkdir(parents=True,exist_ok=True)
    model=RotationNet(image).to(device);opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    ckpt=out/'checkpoints'/f'{arm}.pt';step_in_arm=0;epoch0=0;batch0=0
    if ckpt.exists():
        state=torch.load(ckpt,map_location=device,weights_only=False);model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        step_in_arm=int(state['step_in_arm']);epoch0=int(state['epoch']);batch0=int(state['batch_offset'])
    frames=train_frames;feat=torch.as_tensor(train_flat['features'],device=device,dtype=torch.float32)
    tids=torch.as_tensor(train_flat['frame_idx'],device=device,dtype=torch.long);targets=torch.as_tensor(train_flat['target']*100.,device=device,dtype=torch.float32)
    n=len(targets);rng=torch.Generator(device='cpu');history=[]
    for epoch in range(epoch0,EPOCHS):
        model.train();rng.manual_seed(SEED+epoch);perm=torch.randperm(n,generator=rng).to(device)
        nb=math.ceil(n/BATCH);start_batch=batch0 if epoch==epoch0 else 0;batch0=0
        for bi in range(start_batch,nb):
            if step_in_arm>=MAX_STEPS_PER_ARM or global_steps['count']>=MAX_GLOBAL_STEPS:break
            j=perm[bi*BATCH:min((bi+1)*BATCH,n)];ii=tids[j]
            x=frames[ii].float()/255. if image else None
            if image:
                mu=x.mean((-1,-2),keepdim=True);sd=x.std((-1,-2),keepdim=True,unbiased=False);x=(x-mu)/(sd+0.02)
            # Reserve a global step atomically before optimization: restarts can
            # consume less work but never exceed the 2,500-step run cap.
            global_steps['count']+=1;atomic_json(out/'global_steps.json',global_steps)
            opt.zero_grad(set_to_none=True);pred=model(x,feat[j])*100.
            loss=F.smooth_l1_loss(pred,targets[j],beta=1.0);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            step_in_arm+=1;history.append(float(loss.detach()))
            if step_in_arm%50==0:
                atomic_json(status,{'status':'training','arm':arm,'epoch':epoch+1,'step_in_arm':step_in_arm,
                    'global_steps':global_steps['count'],'global_step_limit':MAX_GLOBAL_STEPS,'train_loss_recent':float(np.mean(history[-50:]))})
                state={'model':model.state_dict(),'optimizer':opt.state_dict(),'step_in_arm':step_in_arm,
                    'epoch':epoch,'batch_offset':bi+1,'recipe_seed':SEED,'arm':arm}
                tmp=ckpt.with_suffix('.pt.tmp');torch.save(state,tmp);os.replace(tmp,ckpt)
        # epoch boundary checkpoint supports deterministic resume.
        state={'model':model.state_dict(),'optimizer':opt.state_dict(),'step_in_arm':step_in_arm,
            'epoch':epoch+1,'batch_offset':0,'recipe_seed':SEED,'arm':arm}
        tmp=ckpt.with_suffix('.pt.tmp');torch.save(state,tmp);os.replace(tmp,ckpt)
        atomic_json(status,{'status':'training','arm':arm,'epoch':epoch+1,'step_in_arm':step_in_arm,
            'global_steps':global_steps['count'],'global_step_limit':MAX_GLOBAL_STEPS,'last_epoch_loss':float(np.mean(history[-nb:])) if history else None})
        if step_in_arm>=MAX_STEPS_PER_ARM or global_steps['count']>=MAX_GLOBAL_STEPS:break
    metric=eval_arm(model,val_records,val_flat,val_frames,device,arm)
    atomic_json(out/f'{arm}_metrics.json',metric)
    return metric

def run_pilot(a,status_file):
    gate=verify_inputs(a.out);atomic_json(a.out/'preflight.json',gate)
    if a.preflight_only:print(json.dumps({'status':'preflight_pass','gate':gate},indent=2));return
    torch.set_num_threads(2);torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for this bounded run')
    device=torch.device('cuda');torch.backends.cudnn.benchmark=False
    trm=json.loads(TRAIN_MANIFEST.read_text());vm=json.loads(VAL_MANIFEST.read_text())
    tmeta={json.loads(s)['id']:json.loads(s) for s in (CACHE/'train_meta.jsonl').open()}
    vmeta={r['id']:{'setting_class':r['class'],'catalog':None,'scene':r['scene_key'],'glb':None} for r in vm['records']}
    train_ids=sorted(trm['records']);val_ids=[r['id'] for r in vm['records']]
    atomic_json(status_file,{'status':'loading_data','pid':os.getpid(),'recipe_seed':SEED,'preflight':gate})
    timg,trec=load_split(train_ids,'train',LABEL_ROOT/'train',tmeta);vimg,vrec=load_split(val_ids,'val',VAL_DIR,vmeta)
    tf=flat_records(trec);vf=flat_records(vrec)
    # Place the immutable cache inputs once; targets are held in separate arrays.
    train_frames=torch.as_tensor(timg,device=device,dtype=torch.uint8);val_frames=torch.as_tensor(vimg,device=device,dtype=torch.uint8)
    atomic_json(status_file,{'status':'training','pid':os.getpid(),'recipe_seed':SEED,'device':os.environ.get('CUDA_VISIBLE_DEVICES'),
      'epochs_max':EPOCHS,'total_step_limit':MAX_GLOBAL_STEPS,'steps_per_arm_max':MAX_STEPS_PER_ARM,'batch_size':BATCH,
      'train_pairs':len(tf['target']),'val_pairs':len(vf['target']),'preflight':gate})
    gs_path=a.out/'global_steps.json';global_steps=json.loads(gs_path.read_text()) if gs_path.exists() else {'count':0,'limit':MAX_GLOBAL_STEPS}
    results={}
    # Zero correction, then matched IMU-only and image+IMU fits with one seed.
    zero_by_id={r['id']:{'delta':np.zeros_like(r['target']),'Rgyro':r['Rgyro'],'Rgt':r['Rgt']} for r in vrec}
    results['zero_gyro']=metrics(vrec,zero_by_id,'zero_gyro')
    atomic_json(a.out/'zero_gyro_metrics.json',results['zero_gyro'])
    torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
    results['imu_only']=train_arm('imu_only',False,trec,tf,train_frames,vrec,vf,val_frames,device,a.out,status_file,global_steps)
    torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
    results['image_imu']=train_arm('image_imu',True,trec,tf,train_frames,vrec,vf,val_frames,device,a.out,status_file,global_steps)
    atomic_json(a.out/'pilot_results.json',{'status':'complete','preflight':gate,'recipe':{
      'name':'r4_rotation_residual_smallcnn','seed':SEED,'epochs_max':EPOCHS,'total_optimizer_step_limit':MAX_GLOBAL_STEPS,
      'step_cap_per_arm':MAX_STEPS_PER_ARM,'batch_size':BATCH,'optimizer':'AdamW(lr=3e-4,wd=1e-4)',
      'loss':'SmoothL1(delta=1 scaled centiradian)','output_clip_deg':5.,'cpu_threads':2,
      'zero_correction':'Rgyro','arms':['IMU-only','images+IMU']},'global_steps':global_steps['count'],'metrics':results})
    atomic_json(status_file,{'status':'complete','pid':os.getpid(),'global_steps':global_steps['count'],
      'result':str(a.out/'pilot_results.json'),'preflight':gate})
    print(json.dumps({'status':'complete','out':str(a.out),'global_steps':global_steps['count']},indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--status-file',type=Path)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    status_file=a.status_file or a.out/'status.json'
    try:run_pilot(a,status_file)
    except BaseException as e:
        gs=a.out/'global_steps.json';count=json.loads(gs.read_text()).get('count',0) if gs.exists() else 0
        atomic_json(status_file,{'status':'failed','pid':os.getpid(),'error':repr(e),'global_steps':count,
            'checkpoint_dir':str(a.out/'checkpoints'),'checkpoint_dir_exists':(a.out/'checkpoints').is_dir()})
        raise
if __name__=='__main__':main()
