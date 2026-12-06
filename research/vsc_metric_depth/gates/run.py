#!/usr/bin/env python3
"""Compare causal startup depth gates on frozen local validation cohorts."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
FOLLOW=WORK/'followup'
CONF=WORK/'confirmation'
sys.path.insert(0,str(FOLLOW))
from run import SensorEpisode, evaluate, sha, summarize, write_json
from playback import CausalGyro

SCENES={'fo':'forest','ro':'room','wa':'warehouse'}
GEOMETRY_FRAME=8
ARMS={
    'off':('row10','off'),
    'delayed_all':('row30','delayed_all'),
}


def image_stats(image):
    img=cv2.resize(image,(80,60),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    if img.ndim==2:
        img=np.repeat(img[...,None],3,axis=-1)
    gray=img.mean(axis=2)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0)
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    mag=np.hypot(gx,gy)
    edge=mag>.12
    axis=(np.minimum(abs(gx),abs(gy))<.25*np.maximum(abs(gx),abs(gy))) & edge
    color=img.max(axis=2)-img.min(axis=2)
    green=img[:,:,1]-(img[:,:,0]+img[:,:,2])*.5
    return np.array([gray.mean(),gray.std(),np.quantile(gray,.1),np.quantile(gray,.9),
        edge.mean(),axis.sum()/max(edge.sum(),1), gx.var()/(gy.var()+1e-6),
        color.mean(),color.std(),green.mean(),(green>.04).mean(),
        gray[:30].mean()-gray[30:].mean(), mag[:30].mean()-mag[30:].mean()])


def geometry(episode, states):
    images=[]
    gyro=CausalGyro()
    rots=[]
    for i in range(GEOMETRY_FRAME+1):
        packet, stamps=episode.window(i)
        rots.append(gyro.to(stamps,packet,int(episode.stamps[i]))@episode.Tbc[:3,:3])
        if i in (0,GEOMETRY_FRAME):
            pic=cv2.resize(episode.image(i),(128,96),interpolation=cv2.INTER_AREA)
            images.append(pic if pic.ndim==2 else cv2.cvtColor(pic,cv2.COLOR_RGB2GRAY))
    a,b=images
    ca=episode.K
    rr=rots[-1].T@rots[0]
    displacement=states[GEOMETRY_FRAME,:3]-states[0,:3]
    out={'enabled':False,'tracked':0,'supported':0,'displacement_m':float(np.linalg.norm(displacement)),
         'estimated_depth_m':None}
    if out['displacement_m']<.025:
        return out
    p=cv2.goodFeaturesToTrack(a,72,.015,5)
    if p is None:
        return out
    flags=dict(winSize=(15,15),maxLevel=2)
    q,st,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,**flags)
    if q is None:
        return out
    back,back_st,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**flags)
    if back is None:
        return out
    ok=st.ravel().astype(bool)&back_st.ravel().astype(bool)&(np.linalg.norm((p-back)[:,0,:],axis=1)<.8)
    p,q=p[ok,0],q[ok,0]
    out['tracked']=len(p)
    if len(p)<12:
        return out
    rays=np.column_stack((p,np.ones(len(p))))@np.linalg.inv(ca).T
    derot=rays@rr.T
    at4=(rays*4-displacement)@rr.T
    valid=(derot[:,2]>.1)&(at4[:,2]>.1)
    derot,at4,q=derot[valid],at4[valid],q[valid]
    def project(r):
        x=r@ca.T
        return x[:,:2]/x[:,2,None]
    shift=project(at4)-project(derot)
    actual=q-project(derot)
    shift2=np.einsum('ij,ij->i',shift,shift)
    ratio=np.einsum('ij,ij->i',actual,shift)/np.maximum(shift2,1e-8)
    cross=np.abs(actual[:,0]*shift[:,1]-actual[:,1]*shift[:,0])/np.sqrt(np.maximum(shift2,1e-8))
    support=(shift2>.65**2)&(cross<1.)&(ratio>0)
    out['supported']=int(support.sum())
    if out['supported']>=8 and out['supported']>=.5*len(shift):
        out['estimated_depth_m']=float(4/np.median(ratio[support]))
        out['enabled']=out['estimated_depth_m']>4.
    return out


def fit(x,y):
    """Ridge linear discriminant; balance classes and retain a fixed midpoint threshold."""
    avg=x.mean(axis=0)
    std=np.maximum(x.std(axis=0),1e-4)
    z=(x-avg)/std
    w=np.where(y, .5/max(y.sum(),1), .5/max((~y).sum(),1))*len(y)
    a=np.column_stack((np.ones(len(y)),z))
    ridge=np.diag([0]+[4]*z.shape[1])
    beta=np.linalg.solve(a.T@(w[:,None]*a)+ridge,a.T@(w*(2*y-1)))
    return avg,std,beta


def predict(model,x):
    avg,std,beta=model
    return float(beta[0]+((x-avg)/std)@beta[1:])


def cache_path(eid, confirm):
    if confirm:
        return CONF/'cache'/(eid+'.npz')
    new=FOLLOW/'cache'/(eid+'.npz')
    return new if new.exists() else WORK/'provider/screen'/(eid+'.npz')


class GatedDepth:
    def __init__(self,cache):
        self.cache=cache
        self.first=int(cache.ts[GEOMETRY_FRAME + 1])
        self.end=int(cache.ts[0])+2_000_000_000
    def get(self,timestamp,mode):
        if self.first<=timestamp<self.end and mode=='delayed_all':
            return self.cache.get(timestamp,'cnn')
        return None


def manifest():
    d=json.loads((FOLLOW/'diagnostics.json').read_text())
    cal=[dict(f,scene=SCENES[f['episode'].split('-')[1]],
              path=str(WORK/'baseline/pool'/(f['episode']+'.zip')),group='dev') for f in d['flights']]
    valid=json.loads((CONF/'manifest.json').read_text())['locally_selected']
    return cal,[dict(f,group='confirm') for f in valid]


def diagnostics(row):
    eid=row['episode']
    confirm=row['group']=='confirm'
    run=(CONF if confirm else FOLLOW)/'runs'/eid
    featurefile=HERE/'features'/f'{eid}.json'
    if featurefile.exists():
        return json.loads(featurefile.read_text())
    ep=SensorEpisode(Path(row['path']),GEOMETRY_FRAME+1)
    with np.load(run/'trajectories.npz',allow_pickle=False) as data:
        assert np.array_equal(data['timestamps_ns'][:len(ep.stamps)],ep.stamps)
        geo=geometry(ep,data['off'][:len(ep.stamps)])
    data={'image':image_stats(ep.image(0)).tolist(),'geometry':geo}
    write_json(featurefile,data)
    return data


def gated_score(row, models):
    eid=row['episode']
    confirm=row['group']=='confirm'
    source=(CONF if confirm else FOLLOW)/'runs'/eid/'result.json'
    base=json.loads(source.read_text())['scores']
    if confirm:
        startup=base['cnn_startup']
    else:
        timing=(FOLLOW/'timing24'/eid/'result.json')
        if not timing.exists():
            timing=FOLLOW/'timing'/eid/'result.json'
        startup=json.loads(timing.read_text())['scores']['cnn_row30_first2s']
    feat=diagnostics(row)
    im=np.asarray(feat['image'])
    decisions={name:predict(model,im)>0 for name,model in models.items()}
    enabled=feat['geometry']['enabled']
    variants={arm:FOLLOW/'build'/arm/'out/solution.wasm' for arm in ('row10','row30')}
    modules={key:sha(path) for key,path in variants.items()}
    combined=evaluate(Path(row['path']),cache_path(eid,confirm),variants,modules,arms=ARMS,
        cache_adapter=GatedDepth,output_dir=HERE/'runs')
    assert abs(combined['scores']['off']['ate_m']-base['off']['ate_m'])<1e-8
    scores={**combined['scores'],'full_startup':startup}
    scores['geometry_gate']=combined['scores']['delayed_all' if enabled else 'off']
    for name,active in decisions.items():
        scores[name]=startup if active else base['off']
    return {'episode':eid,'cohort':row,'image_decisions':decisions,'geometry':feat['geometry'],'scores':scores}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-minutes',type=float,default=35)
    args=parser.parse_args()
    (HERE/'features').mkdir(exist_ok=True)
    dev,confirm=manifest()
    x=np.array([diagnostics(row)['image'] for row in dev])
    labels={name:np.array([r['scene'] in scenes for r in dev])
            for name,scenes in [('image_warehouse',{'warehouse'}),('image_open',{'forest','warehouse'})]}
    models={name:fit(x,y) for name,y in labels.items()}
    write_json(HERE/'frozen_gates.json',{'calibration':[r['episode'] for r in dev],
        'models':{k:[a.tolist() for a in v] for k,v in models.items()},
        'geometry':{'decision_frame':GEOMETRY_FRAME,'minimum_displacement_m':.025,'far_threshold_m':4.}})
    deadline=time.monotonic()+args.wait_minutes*60
    results=[]
    for row in confirm:
        source=CONF/'runs'/row['episode']/'result.json'
        while not source.exists() and time.monotonic()<deadline:
            time.sleep(5)
        if not source.exists():
            raise TimeoutError(f'confirmation trajectory missing: {row["episode"]}')
        result=gated_score(row,models)
        results.append(result)
        names=list(result['scores'])
        summarize(results,len(confirm),arms=names,output=HERE/'confirmation_summary.json')
        print(f'{len(results)}/{len(confirm)}',row['episode'],result['image_decisions'],
              result['geometry'],flush=True)
    # Label associations on calibration are evaluated leave-one-asset-out.
    predictions=[]
    for i,row in enumerate(dev):
        train=np.array([r['asset_key']!=row['asset_key'] for r in dev])
        predictions.append({'episode':row['episode'],'scene':row['scene'],
            'decisions':{name:predict(fit(x[train],y[train]),x[i])>0 for name,y in labels.items()},
            'geometry':diagnostics(row)['geometry']})
    write_json(HERE/'dev_decisions.json',predictions)


if __name__=='__main__':
    main()
