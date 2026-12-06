#!/usr/bin/env python3
"""Apply precomputed causal post-vision body residuals to production outputs.
Input JSON: {flight, rows:[{anchor_ns, endpoint_ns, residual_body_m:[x,y,z]}]}.
Requires exact timestamps on cached production trajectory and nonoverlap. This
is baseline-state output-only host replay, not an estimator feedback rollout.
"""
import argparse,json,io,zipfile
from pathlib import Path
import numpy as np
from output_replay import R,B,rotation
p=argparse.ArgumentParser();p.add_argument('predictions',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--estimate',type=Path);a=p.parse_args();data=json.loads(a.predictions.read_text());f=data['flight'];est=np.loadtxt(a.estimate if a.estimate else next((B/f/'report/logs').glob('*/estimate.tum')));orient=rotation(est[:,4:8]);delta=np.zeros_like(est[:,1:4]);previous=-1
with zipfile.ZipFile(R.parent/'gen3/out/keep'/f'{f}.zip') as z:
 ep=json.loads(z.read(f+'/episode.json'));gt=np.loadtxt(io.BytesIO(z.read(f+'/mav0/state_groundtruth_estimate0/data.csv')),delimiter=',',comments='#')
T=np.asarray(ep['config']['imu']['T_imu_cam']).reshape(4,4);assert np.linalg.norm(T[:3,3])<1e-12
for row in data['rows']:
 ta=row['anchor_ns']*1e-9;tb=row['endpoint_ns']*1e-9;ia=int(np.argmin(abs(est[:,0]-ta)));ib=int(np.argmin(abs(est[:,0]-tb)));assert abs(est[ia,0]-ta)<1e-6 and abs(est[ib,0]-tb)<1e-6 and ia>=previous and ib>ia
 v=np.asarray(row['residual_body_m']);assert v.shape==(3,) and np.isfinite(v).all();delta[ib]+=orient[ia]@T[:3,:3].T@v;previous=ib
out=est.copy();out[:,1:4]+=np.cumsum(delta,axis=0)
t=gt[:,0]*1e-9;assert est[0,0]>=t[0] and est[-1,0]<=t[-1];g=np.stack([np.interp(est[:,0],t,gt[:,k]) for k in (1,2,3)],axis=1);grot=rotation(gt[[np.argmin(abs(t-est[0,0]))]][:,[5,6,7,4]])[0];ref=(g-g[0])@grot@T[:3,:3]
rmse=lambda x:float(np.sqrt(np.mean(np.sum((x-ref)**2,axis=1))))
a.out.write_text(json.dumps({'flight':f,'prediction_file':str(a.predictions),'rows':len(data['rows']),'base_ate_m':rmse(est[:,1:4]),'corrected_ate_m':rmse(out[:,1:4]),'scope':'cached production-state causal output replay; no filter feedback'},indent=2)+'\n');print(a.out.read_text())
