#!/usr/bin/env python3
"""Offline diagnostic: integrate oracle camera velocity with true/estimated rotations.
No MSCKF updates; these sensitivities are not downstream filter ablations.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research import wasm_eval as W
from viobench.tools.runner.score import load_estimates
from viobench.tools.geometry import poses_to_matrices


def skew(v):
    x,y,z=v;return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])


def true_tilt_rotations(Re,Rg,g0):
    result=[]
    for re,rg in zip(Re,Rg):
        u=re@rg.T@g0;u/=np.linalg.norm(u)
        c=float(np.clip(u@g0,-1,1));w=np.cross(u,g0)
        if c < -0.999999:raise ValueError('Antipodal tilt: do not choose arbitrary heading')
        K=skew(w);Q=np.eye(3)+K+K@K/(1+c)
        result.append(Q@re)
    out=np.array(result)
    assert np.max(np.abs(np.einsum('nji,j->ni',out,g0)-np.einsum('nji,j->ni',Rg,g0)))<1e-8
    return out


def true_heading_rotations(Re,Rg,g0):
    # Closest rotation to GT obtainable by rotating estimated attitude about
    # gravity only. This preserves its estimated gravity direction in the body.
    G=skew(g0);P=np.eye(3)-np.outer(g0,g0);out=[]
    for re,rg in zip(Re,Rg):
        M=re@rg.T;angle=np.arctan2(np.trace(M@G),np.trace(M@P))
        Q=np.outer(g0,g0)+np.cos(angle)*P+np.sin(angle)*G
        out.append(Q@re)
    out=np.array(out)
    assert np.max(np.abs(np.einsum('nji,j->ni',out,g0)-np.einsum('nji,j->ni',Re,g0)))<1e-8
    return out


def integrate(v,t,period):
    out=np.zeros_like(v);last=0;p=np.zeros(3)
    for k in range(1,len(t)):
        if k%period==0:
            p=p+(t[k]-t[last])*(v[last]+v[k])/2;last=k;out[k]=p
        else:out[k]=p+(t[k]-t[last])*v[last]
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,default=ROOT.parent/'gen3');ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();g=a.workspace
    panel=json.loads((g/'research/round4_20261127/zero_control.json').read_text())['rows'];rows=[]
    for r in panel:
        ep=W.read_episode(g/'pools/v3val'/f"{r['id']}.zip",frames='none');gt=ep.ground_truth_state();Rg=poses_to_matrices(gt)[:,:3,:3]
        wc=poses_to_matrices(ep.camera_poses_world());g0=wc[0,:3,:3].T@np.array([0,0,-1.]);row={'id':r['id'],'scene':r['scene'],'arms':{}}
        rs={'true_rotation':Rg}
        matches=sorted((g/'evals/an_snace6e1/v3val').glob(f"*/{r['id']}/report/logs/*/estimate.tum"))
        if matches:
            est=load_estimates(matches[0],ep.frame_times)
            if np.isfinite(est).all():
                Re=poses_to_matrices(est)[:,:3,:3];rs.update(estimated_rotation=Re,true_tilt_minimal_correction=true_tilt_rotations(Re,Rg,g0),true_heading_preserve_estimated_tilt=true_heading_rotations(Re,Rg,g0))
        for n,R in rs.items():
            v=np.einsum('nij,nj->ni',R,gt[:,7:10])
            for period in (1,10):
                p=integrate(v,ep.frame_times,period);e=p-gt[:,:3];z=e@g0;h=e-z[:,None]*g0
                row['arms'][f'{n}_period{period}']={'ate_m':float(np.sqrt(np.mean(np.sum(e*e,axis=1)))),
                    'vertical_rms_m':float(np.sqrt(np.mean(z*z))),
                    'horizontal_vector_rms_m':float(np.sqrt(np.mean(np.sum(h*h,axis=1))))}
        rows.append(row)
    names=sorted(rows[0]['arms']);summary={n:{s:float(np.mean([r['arms'][n]['ate_m'] for r in rows if r['scene']==s])) for s in ('ro','wa','fo')} for n in names}
    result={'status':'complete','n':len(rows),'method':'Oracle camera-k velocity rotated into camera0 and integrated with past/current samples; 20Hz trapezoidal integration or 2Hz endpoint correction with constant-velocity propagation between updates.',
        'limitations':['Not an MSCKF measurement intervention or deployable estimator.','No IMU between velocity observations; do not equate period10 result to the existing .185m MSCKF oracle.','True tilt is minimal world-gravity alignment, with no extra yaw-axis rotation, rather than an Euler-angle overwrite.','This uses existing baseline rotations without estimator feedback.'],'summary_mean_episode_ate_m':summary,'rows':rows}
    a.out.parent.mkdir(exist_ok=True,parents=True);a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
