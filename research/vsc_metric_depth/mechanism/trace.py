#!/usr/bin/env python3
"""Trace accepted augmented batches and A2 on the frozen activation cases."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

# Import mechanism/run.py first in this standalone script. It loads the followup helper.
from depth_sources import HERE, WORK, FOLLOW, Sources, build, sha, write_json
from playback import SensorEpisode
from cache import DepthCache
from transport import playback
from viobench.tools.runner.engine import Engine
from viobench.tools.runner.sandbox import Sandbox
from viobench.tools.datasets import storage
from viobench.tools.geometry import interpolate_poses, poses_to_matrices, invert

WIDTH=93
SLICES={
    'body_rotation_world':(0,9),'body_velocity_world':(9,12),'body_position_world':(12,15),
    'gyro_bias':(15,18),'accel_bias':(18,21),'covariance_diag_core':(21,39),
    'attempted_depth_residual_count_sum_squares_beyond3s':(39,43),
    'accepted_count_nis_ratio_sum':(43,45),'tri_count_eigen_ratio_sum':(45,47),
    'visual_update_count':(47,48),'net_visual_update_core_delta':(48,63),
    'depth_batch_update_count':(63,64),'net_depth_batch_core_delta':(64,79),
    'a2_update_count':(79,80),'last_a2_prediction':(80,83),'last_a2_scaled_innovation':(83,86),
    'last_a2_world_velocity_correction':(86,89),'clone_count_interval_and_core_cov_cross':(89,93),
}


def instrument(source):
    def replace(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError(f'nonunique trace insertion: {old}')
        source=source.replace(old,new,1)

    point='static int D = CORE;'
    replace(point,point+'''
static double trace_state[93];
static double trace_rows[512][12];
static int trace_row_n;
static int trace_depth_this_batch;
static int trace_on = 0;
__attribute__((export_name("trace_enable"))) void trace_enable(int value) { trace_on = value; }
__attribute__((export_name("trace_rows_read"))) double *trace_rows_read(void) { return &trace_rows[0][0]; }
__attribute__((export_name("trace_rows_count"))) int trace_rows_count(void) { return trace_row_n; }
''')
    point='static void lc_apply(void) {\n    double sd[3]'
    replace(point,point) # Ensure A2 definition, rather than its prototype, is present.
    a=source.index(point)
    b=source.index('/* called once per step after the IMU part',a)
    segment=source[a:b]
    marker='update(r, Hs, 3, 1.0, INFINITY);'
    assert segment.count(marker)==2
    trace_a2='''do {
            double before[3];
            if (trace_on) for(int t=0;t<3;t++) before[t]=vel[t];
            int ok=update(r,Hs,3,1.0,INFINITY);
            if(trace_on && ok) {
                trace_state[79]++;
                for(int t=0;t<3;t++) {
                    trace_state[80+t]=mu[t]; trace_state[83+t]=r[t]; trace_state[86+t]=vel[t]-before[t];
                }
            }
        } while(0);'''
    source=source[:a]+segment.replace(marker,trace_a2)+source[b:]
    point='    int weak = lmin < tri_min_eig * lmax;'
    replace(point,point+'''
    if(trace_on && lmax>0) { trace_state[45]++; trace_state[46]+=lmin/lmax; }
''')
    a=source.index('static int feature_rows(')
    b=source.index('static int build_rows(',a)
    part=source[a:b]
    point='    double pf[3];'
    assert part.count(point)==1
    part=part.replace(point,point+'\n    int trace_row_id=-1;')
    point='        rr[row]=w*depth_residual;'
    assert part.count(point)==1
    part=part.replace(point,point+'''
        if(trace_on && !g_dx && trace_row_n<512){
            trace_row_id=trace_row_n++;
            double *v=trace_rows[trace_row_id];
            v[0]=frame_no;v[1]=o.cid[0];v[2]=o.n;v[3]=o.x[0]*fx+cx;v[4]=o.y[0]*fy+cy;
            v[5]=md_z;v[6]=pc[2];v[7]=depth_residual;v[8]=-1;v[9]=0;v[10]=last_t;
            double angle=0,front[3]={o.x[0],o.y[0],1},wu[3];m3vec(Rwc,front,wu);
            for(int i=1;i<o.n;i++){
                double wc[9],p[3],ray[3]={o.x[i],o.y[i],1},wv[3];
                camera_pose(&clones[ci[i]],wc,p);m3vec(wc,ray,wv);
                const double norm=sqrt((wu[0]*wu[0]+wu[1]*wu[1]+wu[2]*wu[2])*(wv[0]*wv[0]+wv[1]*wv[1]+wv[2]*wv[2]));
                const double cosang=(wu[0]*wv[0]+wu[1]*wv[1]+wu[2]*wv[2])/norm;
                const double ang=acos(fmin(1,fmax(-1,cosang))); if(ang>angle)angle=ang;
            }
            v[11]=angle;
        }
''')
    point='    tc_nis += m2 / gq;'
    assert part.count(point)==1
    part=part.replace(point,point+'''
    if(trace_row_id>=0) {
        trace_rows[trace_row_id][8]=m2/gq;
        trace_rows[trace_row_id][9]=m2<=gq;
    }
    if(trace_on && md_z>0 && !g_dx && m2<=gq) {
        trace_state[43]++; trace_state[44]+=m2/gq; trace_depth_this_batch=1;
    }
''')
    source=source[:a]+part+source[b:]
    point='static int build_rows(Obs *batch, int nbatch) {'
    replace(point,point+'\n    trace_depth_this_batch=0;')
    wrapper='''
static int trace_visual_update(const double *r, const double *H, int k, double noise, double gate) {
    if(!trace_on) return update(r,H,k,noise,gate);
    double old[15],delta[15], oldR[9];
    for(int i=0;i<9;i++) oldR[i]=R[i];
    for(int i=0;i<3;i++){ old[3+i]=vel[i];old[6+i]=pos[i];old[9+i]=bg[i];old[12+i]=ba[i]; }
    int ok=update(r,H,k,noise,gate);
    if(ok) {
        double rel[9]; m3tmul(oldR,R,rel);
        delta[0]=(rel[7]-rel[5])*.5; delta[1]=(rel[2]-rel[6])*.5; delta[2]=(rel[3]-rel[1])*.5;
        for(int i=0;i<3;i++){delta[3+i]=vel[i]-old[3+i];delta[6+i]=pos[i]-old[6+i];
            delta[9+i]=bg[i]-old[9+i];delta[12+i]=ba[i]-old[12+i];}
        trace_state[47]++;
        for(int i=0;i<15;i++) trace_state[48+i]+=delta[i];
        if(trace_depth_this_batch){
            trace_state[63]++;
            for(int i=0;i<15;i++) trace_state[64+i]+=delta[i];
        }
    }
    return ok;
}
'''
    # Production builds the single-iteration branch. Place the wrapper
    # after the preprocessor branches so other measurement families stay intact.
    point='''#else
static void msckf_update(Obs *batch, int nbatch) {
    int k = build_rows(batch, nbatch);
    if (k) update(rbig, Hbig, k, (PIXEL_STD / fx) * (PIXEL_STD / fx), INFINITY);
}'''
    replace(point,'#else\n'+wrapper+point[len('#else\n'):].replace(' update(', ' trace_visual_update('))
    source+='''
__attribute__((export_name("trace_read"))) double *trace_read(void) {
    for(int i=0;i<9;i++) trace_state[i]=R[i];
    for(int i=0;i<3;i++){
        trace_state[9+i]=vel[i];trace_state[12+i]=pos[i];trace_state[15+i]=bg[i];trace_state[18+i]=ba[i];
    }
    for(int i=0;i<18;i++) trace_state[21+i]=Pm[i*MAXD+i];
    for(int i=0;i<4;i++) trace_state[39+i]=md_stats[i];
    trace_state[89]=nclones;trace_state[90]=clone_every;
    trace_state[91]=Pm[P*MAXD+V]; trace_state[92]=Pm[V*MAXD+BA];
    return trace_state;
}
'''
    return source


def errors(episode, states):
    t,raw=storage._read_csv(episode.tree.read_bytes('mav0/state_groundtruth_estimate0/data.csv'))
    t=(t-episode.origin)/1e9
    poses=np.column_stack((raw[:,1:4],raw[:,5:8],raw[:,4]))
    cameras=poses_to_matrices(interpolate_poses(t,poses,episode.times))@episode.Tbc
    first=cameras[0]
    relative=invert(first)@cameras
    estimate_r=poses_to_matrices(states[:,:7])[:,:3,:3]
    reference_r=relative[:,:3,:3]
    rotation=estimate_r@reference_r.transpose(0,2,1)
    # Align error axes to the simulator's gravity frame without fitting trajectory alignment.
    error_r_world=first[:3,:3]@rotation@first[:3,:3].T
    dt=.001
    start=np.maximum(t[0],episode.times-dt)
    end=np.minimum(t[-1],episode.times+dt)
    before=poses_to_matrices(interpolate_poses(t,poses,start))@episode.Tbc
    after=poses_to_matrices(interpolate_poses(t,poses,end))@episode.Tbc
    truth_v=(after[:,:3,3]-before[:,:3,3])/(end-start)[:,None]
    estimated_v=(first[:3,:3]@estimate_r@states[:,7:10,None])[:,:,0]
    return {
        'position_error_world_m':(states[:,:3]-relative[:,:3,3])@first[:3,:3].T,
        'velocity_error_world_mps':estimated_v-truth_v,
        'orientation_error_world_xyz_deg':np.degrees(np.stack((
            np.arctan2(error_r_world[:,2,1],error_r_world[:,2,2]),
            np.arcsin(np.clip(-error_r_world[:,2,0],-1,1)),
            np.arctan2(error_r_world[:,1,0],error_r_world[:,0,0])),axis=1)),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-only',action='store_true')
    args=parser.parse_args()
    module=build('trace',instrument((FOLLOW/'build/row30/solution.c').read_text()),.30)
    gate=json.loads((WORK/'gates/confirmation_summary.json').read_text())
    targets=[r for r in gate['flights'] if r['geometry']['enabled']]
    assert len(targets)==5
    sources=['off','cnn','exact']
    out=HERE/'telemetry'
    out.mkdir(exist_ok=True)
    write_json(out/'schema.json',{'columns':SLICES,'wasm_sha256':sha(module),
        'corrections':'Net nominal-state correction for complete visual batches, plus A2 velocity correction. No per-factor Kalman attribution.',
        'covariance':'18 core diagonal entries, plus one position/velocity and one velocity/accel-bias cross entry',
        'row_columns':['processing_frame','anchor_clone_id','obs_count','anchor_u','anchor_v','input_z','triangulated_z',
                       'log_residual','nis_over_gate','under_gate','last_imu_t_s','max_derotated_parallax_rad'],
        'depth_innovation':'Pre-projection residual sums and accepted track-batch NIS ratio; acceptance count uses the existing gate'})
    for row in targets[:1] if args.first_only else targets:
        eid=row['episode']
        dest=out/eid
        dest.mkdir(exist_ok=True)
        flight=SensorEpisode(Path(row['cohort']['path']),1200)
        cache=DepthCache(WORK/'confirmation/cache'/f'{eid}.npz')
        engine=Engine()
        guests={name:Sandbox(module,engine,log_dir=dest/name) for name in sources}
        for guest in guests.values():
            guest.instance.exports(guest.store)['trace_enable'](guest.store,1)
        states={name:np.empty((1200,13)) for name in sources}
        telemetry={name:np.empty((1200,WIDTH)) for name in sources}
        fuel={name:np.empty(1200,dtype=np.int64) for name in sources}

        def collect(i,_t,step,_guests):
            for name,guest in guests.items():
                value=step[name]
                states[name][i]=np.r_[value.pose,value.twist]
                fuel[name][i]=value.fuel
                ptr=guest.instance.exports(guest.store)['trace_read'](guest.store)
                telemetry[name][i]=np.frombuffer(guest.memory.read(guest.store,ptr,ptr+WIDTH*8),dtype='<f8')
        playback(flight,guests,Sources(cache,116),{k:k for k in sources},collect)
        data={'timestamps_ns':flight.stamps}
        summary={}
        for name in sources:
            metrics=errors(flight,states[name])
            ate=float(np.sqrt(np.mean(np.sum(metrics['position_error_world_m']**2,axis=1))))
            if name in ('off','cnn'):
                key='geometry_gate' if name=='cnn' else 'off'
                assert abs(ate-row['scores'][key]['ate_m'])<1e-8, (eid,name,ate)
            data[f'{name}_state']=states[name]
            data[f'{name}_telemetry']=telemetry[name]
            data[f'{name}_fuel']=fuel[name]
            data.update({f'{name}_{k}':v for k,v in metrics.items()})
            guest=guests[name]
            exports=guest.instance.exports(guest.store)
            count=exports['trace_rows_count'](guest.store)
            ptr=exports['trace_rows_read'](guest.store)
            data[f'{name}_depth_rows']=np.frombuffer(
                guest.memory.read(guest.store,ptr,ptr+count*12*8),dtype='<f8').reshape(count,12)
            summary[name]={'ate_m':ate}
        for name in ('cnn','exact'):
            mask=np.max(abs(states[name]-states['off']),axis=1)>1e-10
            i=int(np.flatnonzero(mask)[0]) if np.any(mask) else None
            summary[name]['first_state_difference_frame']=i
            summary[name]['first_state_difference_s']=float(flight.times[i]) if i is not None else None
        np.savez_compressed(dest/'trace.npz',**data)
        write_json(dest/'result.json',summary)
        print(eid,summary,flush=True)


if __name__=='__main__':
    main()
