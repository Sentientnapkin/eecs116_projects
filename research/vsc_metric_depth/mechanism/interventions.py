#!/usr/bin/env python3
"""Test cheap startup changes and one-shot state oracles on activated cases."""
import json
from pathlib import Path

import cv2
import numpy as np

from depth_sources import HERE, WORK, FOLLOW, build, sha, summarize, write_json
from playback import SensorEpisode
from viobench.tools.datasets import storage
from viobench.tools.geometry import interpolate_poses, poses_to_matrices
from viobench.tools.runner.engine import Engine
from viobench.tools.runner.sandbox import Sandbox

ARMS=('off','clone6','next_a2_sigma_double','oracle_velocity','oracle_tilt','oracle_velocity_tilt')
APPLY_FRAME=9


def make_source():
    s=(FOLLOW/'build/row30/solution.c').read_text()
    def replace(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new,1)
    a='static double md_stats[4];'
    replace(a,a+'''
static int mech_long_clone, mech_weak_anchor, mech_oracle;
static int mech_v_applied, mech_t_applied, mech_a_applied, mech_c_applied;
static double mech_t[3], mech_v[3], mech_A[9];
__attribute__((export_name("mech_ctl"))) void mech_ctl(int command) {
    if(command==1) mech_long_clone=1;
    if(command==2) mech_long_clone=0;
    if(command==3) mech_weak_anchor=1;
}
__attribute__((export_name("mech_truth"))) double *mech_truth(void) { return mech_v; }
__attribute__((export_name("mech_matrix"))) double *mech_matrix(void) { return mech_A; }
__attribute__((export_name("mech_tilt"))) double *mech_tilt(void) { return mech_t; }
__attribute__((export_name("mech_oracle_enable"))) void mech_oracle_enable(int mode) { mech_oracle=mode; }
__attribute__((export_name("mech_counts"))) int mech_counts(void) {
    return mech_c_applied | (mech_a_applied<<12) | (mech_v_applied<<16) | (mech_t_applied<<20);
}
static void mech_apply(void) {
    if(mech_oracle&1){
        double Rc0[9],A[9],target[3],r[3];
        m3mul(R0,R_bc,Rc0); m3mul(Rc0,mech_A,A); m3vec(A,mech_v,target);
        memset(Hs,0,sizeof Hs);
        for(int i=0;i<3;i++){r[i]=target[i]-vel[i]; Hs[i*MAXD+V+i]=1;}
        mech_v_applied+=update(r,Hs,3,.02*.02,INFINITY);
    }
    if(mech_oracle&2){
        double z[3]={0,0,1},pred[3],H[9],r[3];
        m3tvec(R,z,pred); skew(pred,H); memset(Hs,0,sizeof Hs);
        for(int i=0;i<3;i++){
            r[i]=mech_t[i]-pred[i];
            for(int j=0;j<3;j++) Hs[i*MAXD+TH+j]=H[3*i+j];
        }
        mech_t_applied+=update(r,Hs,3,.003*.003,INFINITY);
    }
    mech_oracle=0;
}
''')
    # A2 is defined earlier than the depth exports. Declare the two counters above its definition.
    decl='static int mech_weak_anchor, mech_a_applied;'
    s=s.replace('static int mech_long_clone, mech_weak_anchor, mech_oracle;', 'static int mech_long_clone, mech_oracle;')
    s=s.replace('static int mech_v_applied, mech_t_applied, mech_a_applied, mech_c_applied;',
                'static int mech_v_applied, mech_t_applied, mech_c_applied;')
    a='static void lc_apply(void) {\n    double sd[3]'
    replace(a,decl+'\n'+a)
    a='sd[i] = s < fl ? fl : s; mu[i] = lc_out[6 + i];\n    }'
    replace(a,a+'''
    if(mech_weak_anchor) {
        for(int i=0;i<3;i++) sd[i]*=2.;
        mech_weak_anchor=0;
        mech_a_applied++;
    }
''')
    a='        clone_every = exp(an_ld) > AN_DTH ? AN_CEF : CLONE_EVERY; min_obs = MIN_OBS; tri_min_eig = TRI_MIN_EIG; chi2_z = CHI2_Z;'
    replace(a,a+'''
        if(mech_long_clone && clone_every<6) {clone_every=6;mech_c_applied++;}
''')
    a='    tc_rows = 0;\n    vision(frame);'
    replace(a,'    if(mech_oracle) mech_apply();\n'+a)
    return s


def oracle(episode):
    ns, data=storage._read_csv(episode.tree.read_bytes('mav0/state_groundtruth_estimate0/data.csv'))
    ts=(ns-episode.origin)/1e9
    body=np.column_stack((data[:,1:4],data[:,5:8],data[:,4]))
    t=episode.times[APPLY_FRAME]
    moments=np.array([episode.times[0],t-.005,t,t+.005])
    b0,before,now,after=poses_to_matrices(interpolate_poses(ts,body,moments))
    return (after[:3,3]-before[:3,3])/.01, (b0@episode.Tbc)[:3,:3].T, now[2,:3]


def main():
    mod=build('interventions',make_source(),.30)
    eligible=[r for r in json.loads((WORK/'gates/confirmation_summary.json').read_text())['flights']
              if r['geometry']['enabled']]
    out=HERE/'interventions'
    out.mkdir(exist_ok=True)
    results=[]
    for rec in eligible:
        eid=rec['episode']
        dest=out/eid
        dest.mkdir(exist_ok=True)
        ep=SensorEpisode(Path(rec['cohort']['path']),1200)
        world_v,rotation,tilt=oracle(ep)
        engine=Engine()
        guests={k:Sandbox(mod,engine,log_dir=dest/k) for k in ARMS}
        xyz={k:np.empty((1200,3)) for k in ARMS}
        fuels={k:np.empty(1200,np.int64) for k in ARMS}
        exports={}
        for k,g in guests.items():
            g.init(ep.guest(g.resolution))
            exports[k]=g.instance.exports(g.store)
        for i,t in enumerate(ep.times):
            im=cv2.resize(ep.image(i),guests['off'].resolution,interpolation=cv2.INTER_AREA)
            if im.ndim==2: im=np.repeat(im[...,None],3,axis=2)
            packet,_=ep.window(i)
            for k,g in guests.items():
                ex=exports[k]
                if i==APPLY_FRAME:
                    if k=='clone6':
                        ex['mech_ctl'](g.store,1)
                    elif k=='next_a2_sigma_double':
                        ex['mech_ctl'](g.store,3)
                    elif k.startswith('oracle_'):
                        mode={'oracle_velocity':1,'oracle_tilt':2,'oracle_velocity_tilt':3}[k]
                        for name,a in [('truth',world_v),('matrix',rotation),('tilt',tilt)]:
                            ptr=ex['mech_'+name](g.store)
                            g.memory.write(g.store,a.astype('<f8').tobytes(),ptr)
                        ex['mech_oracle_enable'](g.store,mode)
                if i==40 and k=='clone6':
                    ex['mech_ctl'](g.store,2)
                value=g.step(t,im,packet)
                xyz[k][i]=value.pose[:3]
                fuels[k][i]=value.fuel
        truth=ep.truth()
        scores={}
        for k,g in guests.items():
            packed=exports[k]['mech_counts'](g.store)
            scores[k]={'ate_m':float(np.sqrt(np.mean(np.sum((xyz[k]-truth)**2,axis=1)))),
                'mean_fuel':float(fuels[k].mean()),'peak_fuel':int(fuels[k].max()),
                'changed_clone_frames':packed&4095,'a2_reweighted':(packed>>12)&15,
                'velocity_oracle_updates':(packed>>16)&15,'tilt_oracle_updates':(packed>>20)&15}
        assert abs(scores['off']['ate_m']-rec['scores']['off']['ate_m'])<1e-8
        row={'episode':eid,'scores':scores,'wasm_sha256':sha(mod)}
        write_json(dest/'result.json',row)
        np.savez_compressed(dest/'positions.npz', timestamps_ns=ep.stamps,truth=truth,**xyz)
        results.append(row)
        summarize(results,len(eligible),arms=ARMS,output=out/'summary.json')
        print(eid,{k:round(s['ate_m'],4) for k,s in scores.items()},flush=True)


if __name__=='__main__':
    main()
