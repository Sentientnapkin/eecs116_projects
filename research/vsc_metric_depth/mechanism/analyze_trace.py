#!/usr/bin/env python3
"""Summarize reproducible first updates and later motion error."""
import csv
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
MODES=('off','cnn','exact')
HORIZONS=(.5,1.,2.,3.,5.,10.,30.,60.)


def aslist(value):
    return np.asarray(value,dtype=float).tolist()


def main():
    result=[]
    for path in sorted((HERE/'telemetry').glob('*/trace.npz')):
        eid=path.parent.name
        score=json.loads(path.with_name('result.json').read_text())
        with np.load(path) as data:
            ts=data['timestamps_ns']*1e-9
            table=[]
            for k in MODES:
                raw=data[k+'_telemetry']
                depth_batch=np.diff(raw[:,63],prepend=0)>0
                a2_events=np.flatnonzero(np.diff(raw[:,79],prepend=0)>0)
                pos=data[k+'_position_error_world_m']
                vel=data[k+'_velocity_error_world_mps']
                rot=data[k+'_orientation_error_world_xyz_deg']
                ev=np.flatnonzero(depth_batch)
                def event(i):
                    if not i:
                        raise ValueError('expected startup update after the first frame')
                    return {
                        't_s':float(ts[i]),
                        'net_visual_th_v_p_bg_ba':aslist(raw[i,64:79]-raw[i-1,64:79]),
                        'position_delta_vs_off_c0_m':aslist(data[k+'_state'][i,:3]-data['off_state'][i,:3]),
                        'velocity_error_world_mps':aslist(vel[i]),
                        'tilt_yaw_error_world_deg':aslist(rot[i]),
                    }
                checkpoints=[]
                for horizon in HORIZONS:
                    i=int(np.argmin(np.abs(ts-horizon)))
                    checkpoints.append({'target_s':horizon,'timestamp_s':float(ts[i]),
                        'position_error_world_m':aslist(pos[i]),'velocity_error_world_mps':aslist(vel[i]),
                        'rotation_error_world_xyz_deg':aslist(rot[i]),
                        'body_gyro_bias_rps':aslist(raw[i,15:18]),'body_accel_bias_mps2':aslist(raw[i,18:21]),
                        'core_marginal_variances':aslist(raw[i,21:39])})
                score[k].update({
                    'accepted_depth_rows':int(raw[-1,43]),'accepted_depth_batches':int(raw[-1,63]),
                    'mean_nis_over_gate_for_accepted':float(raw[-1,44]/raw[-1,43]) if raw[-1,43] else None,
                    'mean_eigen_ratio':float(raw[-1,46]/raw[-1,45]),
                    'first_batch':event(ev[0]) if len(ev) else None,'last_batch_s':float(ts[ev[-1]]) if len(ev) else None,
                    'position_rmse_world_m':aslist(np.sqrt(np.mean(pos*pos,axis=0))),
                    'velocity_rmse_world_mps':aslist(np.sqrt(np.mean(vel*vel,axis=0))),
                    'rotation_rmse_world_xyz_deg':aslist(np.sqrt(np.mean(rot*rot,axis=0))),
                    'early_a2_updates':[{'t_s':float(ts[i]),'prediction':aslist(raw[i,80:83]),
                        'scaled_innovation':aslist(raw[i,83:86]),
                        'velocity_correction_world':aslist(raw[i,86:89])} for i in a2_events if ts[i]<5],
                    'checkpoints':checkpoints,
                })
                for i in range(len(ts)):
                    table.append([k,ts[i],*pos[i],*vel[i],*rot[i],*raw[i,15:21],*raw[i,21:39],raw[i,63],raw[i,79]])
            with path.with_name('errors.csv').open('w',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(['arm','seconds',*[f'{group}_{axis}' for group in
                    ('pos_error_m','vel_error_mps','orientation_error_deg','est_gyro_bias','est_accel_bias')
                    for axis in 'xyz'],*[f'P_core_{j}' for j in range(18)],'depth_batches','a2_updates'])
                writer.writerows(table)
        result.append({'episode':eid,'arms':score})
    (HERE/'trace_summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
