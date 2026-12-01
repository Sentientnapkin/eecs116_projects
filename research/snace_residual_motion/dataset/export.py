#!/usr/bin/env python3
"""Export verified exposure-matched post-vision observations, preserving gaps."""
import argparse,io,json,sys,zipfile
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; P=H.parents[1]
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.geometry import interpolate_poses,poses_to_matrices
FEATURES=['duration_s','pre_vision_x','pre_vision_y','pre_vision_z','cv_x','cv_y','cv_z','velocity_world_x','velocity_world_y','velocity_world_z','gyro_bias_x','gyro_bias_y','gyro_bias_z','accel_bias_x','accel_bias_y','accel_bias_z','clone_count','vision_rows','anchor_clone_matches'] + [f'imu_summary_{i}' for i in range(12)]
def export(fid,split,log,archive,out):
 z=np.load(P/'stage2_translation_full/data'/split/(fid+'.npz'))
 rows=[]
 for line in Path(log).read_text().splitlines():
  if line.startswith('DS_ROW '):rows.append(np.array([float(x) for x in line.split()[1:]]))
 if not rows:raise ValueError('no capture rows')
 r=np.stack(rows); frame=r[:,0].astype(int); assert np.all(frame%5==0) and np.all(np.diff(frame)>0)
 k=(z['input_horizon_frames']==5); lut={(int(a),int(b)):i for i,(a,b) in enumerate(zip(z['input_frame_index_a'],z['input_frame_index_b'])) if k[i]}
 ids=np.array([lut[((f-5)//5,f//5)] for f in frame]); times=z['input_endpoint_times_s'][ids]
 np.testing.assert_allclose(r[:,1:3],times,atol=1e-8,rtol=0)
 with zipfile.ZipFile(archive) as zz:
  info=json.loads(zz.read(fid+'/episode.json')); gt=np.loadtxt(io.BytesIO(zz.read(fid+'/mav0/state_groundtruth_estimate0/data.csv')),delimiter=',',comments='#')
 bc=np.array(info['config']['imu']['T_imu_cam']).reshape(4,4); assert np.linalg.norm(bc[:3,3])<1e-10
 truth=poses_to_matrices(interpolate_poses(gt[:,0]*1e-9,gt[:,[1,2,3,5,6,7,4]],np.r_[times[0,0],times.ravel()]))
 rc0=truth[0,:3,:3]@bc[:3,:3]; pairs=truth[1:,:3,3].reshape(-1,2,3); target=(pairs[:,1]-pairs[:,0])@rc0
 # Verify the GT coordinate relation independently against precomputed body labels.
 body=truth[1:,:3,:3].reshape(-1,2,3,3)[:,0]; direct=np.einsum('nji,nj->ni',body,pairs[:,1]-pairs[:,0]);np.testing.assert_allclose(direct,z['label_gt_body_displacement_m'][ids],atol=2e-5,rtol=1e-5)
 pre=r[:,6:9];cv=r[:,9:12]; g=np.column_stack((times[:,1]-times[:,0],pre,cv,r[:,21:30],r[:,30:33],z['input_imu_summary_mean_std'][ids])).astype('float32')
 assert g.shape[1]==len(FEATURES); prior=np.zeros((len(r),4,3),np.float32);prior[:,0]=r[:,3:6];prior[:,1]=cv
 mask=np.zeros((len(r),4),np.uint8);mask[:,:2]=1
 images=z['images0'];assert images.shape[0]>=max(frame)//5+1
 pair=np.stack((images[(frame-5)//5,::3,::4],images[frame//5,::3,::4]),axis=1)
 out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp.npz')
 np.savez_compressed(tmp,anchor_ns=np.rint(times[:,0]*1e9).astype('int64'),endpoint_ns=np.rint(times[:,1]*1e9).astype('int64'),global_features=g,global_mask=np.column_stack((np.ones((len(r),19),np.uint8),z['input_imu_summary_mask'][ids])),prior_body_m=prior,prior_mask=mask,R_anchor_to_ref=r[:,12:21].reshape(-1,3,3).astype('float32'),gt_delta_ref_m=target.astype('float32'),images=pair)
 tmp.replace(out)
 print(fid,'rows',len(r),'longest contiguous',max(map(len,np.split(frame,np.flatnonzero(np.diff(frame)!=5)+1))),'gt body max disagreement',float(np.max(np.abs(direct-z['label_gt_body_displacement_m'][ids]))),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('fid');p.add_argument('split');p.add_argument('log');p.add_argument('archive');p.add_argument('out');a=p.parse_args();export(a.fid,a.split,a.log,a.archive,a.out)
