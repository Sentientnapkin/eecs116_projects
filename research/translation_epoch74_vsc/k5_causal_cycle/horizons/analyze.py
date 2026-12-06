#!/usr/bin/env python3
"""Measure accumulated K5 motion errors with a fixed scene-level split."""
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/'next/information'
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.geometry import interpolate_poses, poses_to_matrices

NAMES=('post','cv','net')
HORIZONS=(.25,.5,1,2,5,10,20)
COMBINATIONS={'post+cv':(0,1),'post+net':(0,2),'post+cv+net':(0,1,2)}


def contiguous(rows):
    cuts=np.flatnonzero(rows['b'][:-1]!=rows['a'][1:])+1
    return [piece for piece in np.split(np.arange(len(rows['a'])),cuts) if len(piece)]


def load_flight(fid, rows):
    run=SRC/'runs/production-3f6ba021'/fid/'report/logs'
    est=np.loadtxt(next(run.glob('*/estimate.tum')))
    with zipfile.ZipFile(SRC/'pool'/f'{fid}.zip') as z:
        info=json.loads(z.read(f'{fid}/episode.json'))
        gt=np.loadtxt(io.BytesIO(z.read(f'{fid}/mav0/state_groundtruth_estimate0/data.csv')),delimiter=',',comments='#')
    bc=np.array(info['config']['imu']['T_imu_cam']).reshape(4,4)
    assert np.linalg.norm(bc[:3,3])<1e-12
    truth=poses_to_matrices(interpolate_poses(gt[:,0]*1e-9,gt[:,[1,2,3,5,6,7,4]],est[:,0]))
    body=truth[:,:3,:3]
    rc0=body[0]@bc[:3,:3]
    production_camera=poses_to_matrices(est[:,1:8])[:,:3,:3]
    estimated_body=rc0@production_camera@bc[:3,:3].T
    a,b=rows['a'],rows['b']
    d=np.stack([rows[name] for name in NAMES],axis=1)
    pred={name:np.einsum('nij,nkj->nki',r[a],d)
          for name,r in [('est_orientation',estimated_body),('gt_orientation',body)]}
    position=truth[:,:3,3]
    y=position[b]-position[a]
    # The estimated-rotation post estimate must telescope to the actual production world displacement.
    np.testing.assert_allclose(pred['est_orientation'][:,0],(est[b,1:4]-est[a,1:4])@rc0.T,atol=1e-8)
    return pred,y,contiguous(rows),(est[:,1:4]@rc0.T, position-position[0], b)


def sums(x,n):
    prefix=np.concatenate((np.zeros_like(x[:1]),np.cumsum(x,axis=0)))
    return prefix[n:]-prefix[:-n]


def fit(models,x,y):
    base=x[:,models[0]]
    diffs=x[:,models[1:]]-base[:,None]
    dims=len(models)-1
    beta=np.linalg.lstsq(diffs.transpose(0,2,1).reshape(-1,dims),(y-base).ravel(),rcond=None)[0]
    return np.r_[1-beta.sum(),beta]


def metrics(e,ids,mask):
    sel=e[mask]
    n=np.linalg.norm(sel,axis=1)
    fs=ids[mask]
    if not len(fs):
        return None
    return {'n':len(fs),'flights':len(np.unique(fs)),'median_m':float(np.median(n)),
            'equal_flight_mean_m':float(np.mean([n[fs==f].mean() for f in np.unique(fs)])),
            'signed_xyz_m':sel.mean(axis=0).tolist(),
            'horizontal_rms_m':float(np.sqrt(np.mean(np.sum(sel[:,:2]**2,axis=1)))),
            'vertical_rms_m':float(np.sqrt(np.mean(sel[:,2]**2)))}


def temporal(flights,orientation):
    result={}
    for i,name in enumerate(NAMES):
        series=[p[orientation][piece,i]-y[piece] for p,y,pieces,_ in flights.values() for piece in pieces]
        means=np.array([s.mean(axis=0) for s in series])
        out={'rms_flight_segment_bias_m_per_k5':float(np.sqrt(np.mean(np.sum(means*means,axis=1))))}
        for lag in (1,2,4,8,20,40):
            left=np.concatenate([s[:-lag] for s in series if len(s)>lag])
            right=np.concatenate([s[lag:] for s in series if len(s)>lag])
            out[f'lag_{lag}_correlation_xyz']=[float(np.corrcoef(left[:,j],right[:,j])[0,1]) for j in range(3)]
        low,energy=0.,0.
        for s in series:
            if len(s)<40:
                continue
            psd=np.sum(abs(np.fft.rfft(s,axis=0))**2,axis=1)
            hz=np.fft.rfftfreq(len(s),.25)
            low+=psd[hz<=.5].sum()
            energy+=psd.sum()
        out['spectral_energy_fraction_at_or_below_0p5hz_including_dc']=float(low/energy)
        result[name]=out
    return result


def main():
    info=json.loads((SRC/'receipt.json').read_text())
    z=np.load(SRC/'matched.npz',allow_pickle=False)
    keep=z['k']==5
    arrays={key:z[key][keep] for key in ('flight','asset','env','a','b','post','cv','net')}
    flights={}
    for fid in np.unique(arrays['flight']):
        index=np.flatnonzero(arrays['flight']==fid)
        index=index[np.argsort(arrays['a'][index])]
        flights[fid]=load_flight(fid,{k:v[index] for k,v in arrays.items()})
    envs={f:str(arrays['env'][np.flatnonzero(arrays['flight']==f)[0]]) for f in flights}
    result={'metadata':{'flights':len(flights),'intervals':int(keep.sum()),'train_assets':info['train_assets'],
                        'test_assets':info['test_assets'],'truth':'interpolated world-from-body pose at exposure'},
            'orientations':{}}
    for orientation in ('est_orientation','gt_orientation'):
        data={}
        for horizon in (*HORIZONS,'full'):
            xx=[]; yy=[]; ff=[]
            for fid,(p,y,pieces,_) in flights.items():
                for ids in pieces:
                    n=len(ids) if horizon=='full' else round(horizon/.25)
                    if len(ids)<n:
                        continue
                    xx.append(sums(p[orientation][ids],n)); yy.append(sums(y[ids],n))
                    ff.extend([fid]*(len(ids)-n+1))
            flights_id=np.array(ff)
            is_test=np.isin([info['flights'][f] for f in flights_id],info['test_assets'])
            data[horizon]=(np.concatenate(xx),np.concatenate(yy),flights_id,is_test)
        prep={}
        for mode,hs in [('single_step',[.25]),('minimize_1_to_10s',[1,2,5,10])]:
            # Equal contribution to squared error from each fitted horizon.
            train_x=[]; train_y=[]
            for h in hs:
                x,y,_,test=data[h]
                w=np.sqrt((~test).sum())
                train_x.append(x[~test]/w); train_y.append(y[~test]/w)
            prep[mode]={k:fit(j,np.concatenate(train_x),np.concatenate(train_y)).tolist()
                        for k,j in COMBINATIONS.items()}
        output={'weights':prep,'temporal_all':temporal(flights,orientation),'horizons':{}}
        for h,(x,y,f,test) in data.items():
            estimates={name:x[:,i] for i,name in enumerate(NAMES)}
            for mode,coeffs in prep.items():
                for combo,w in coeffs.items():
                    estimates[f'{mode}:{combo}']=np.einsum('nki,k->ni',x[:,COMBINATIONS[combo]],w)
            out={}
            for k,v in estimates.items():
                err=v-y
                out[k]={'test':metrics(err,f,test),'all':metrics(err,f,np.ones(len(f),dtype=bool)),
                        'by_test_scene':{e:metrics(err,f,test&np.array([envs[fid]==e for fid in f]))
                                         for e in sorted(set(envs.values()))}}
            output['horizons'][str(h)]=out
        result['orientations'][orientation]=output
    result['causal_output_ate'] = output_ate(flights, info, result['orientations']['est_orientation']['weights'])
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for orientation,d in result['orientations'].items():
        print(orientation)
        for h,m in d['horizons'].items():
            print(h,[(k,round(m[k]['test']['equal_flight_mean_m'],4)) for k in (
                'post','cv','net','single_step:post+cv+net','minimize_1_to_10s:post+cv+net')],flush=True)
    print('causal output:',{name:round(row['test_mean_ate_m'],4) for name,row in result['causal_output_ate'].items()})


def output_ate(flights, info, weights):
    """Update translation only as each K5 endpoint becomes available."""
    arms={'off':(None,0.)}
    for mode in ('single_step','minimize_1_to_10s'):
        for combo in ('post+cv','post+cv+net'):
            for tau in (0.,2.):
                coeff=np.zeros(len(NAMES))
                coeff[list(COMBINATIONS[combo])]=weights[mode][combo]
                arms[f'{mode}:{combo}:tau{tau:g}']=(coeff,tau)
    by_arm={}
    for name,(w,tau) in arms.items():
        records={}
        for fid,(pred,_,_,trajectories) in flights.items():
            main,truth,ends=trajectories
            corrections=np.zeros_like(main)
            if w is not None:
                k5=pred['est_orientation']
                corrections[ends]=np.einsum('nki,k->ni',k5,w)-k5[:,0,:]
            if tau:
                decay=np.exp(-.05/tau)
                for j in range(1,len(main)):
                    corrections[j]+=decay*corrections[j-1]
            else:
                corrections=np.cumsum(corrections,axis=0)
            error=main+corrections-truth
            records[fid]=float(np.sqrt(np.mean(np.sum(error*error,axis=1))))
        test=[v for f,v in records.items() if info['flights'][f] in info['test_assets']]
        by_arm[name]={'test_mean_ate_m':float(np.mean(test)), 'test_median_ate_m':float(np.median(test)),
                      'per_flight_ate_m':records,
                      'decay_seconds':tau,'weight_post_cv_net':w.tolist() if w is not None else None}
    return by_arm


if __name__=='__main__':
    main()
