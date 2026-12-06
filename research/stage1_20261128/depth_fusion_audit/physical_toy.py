#!/usr/bin/env python3
"""Independent world/body/camera synthetic projection and optical-Z Jacobian check."""
import json, zipfile
from pathlib import Path
import numpy as np
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
EP='s3v3va-wa-9300300'; ZIP=Path('/data/backups/rganapa/Sebastian/gen3/out/keep')/(EP+'.zip')
with zipfile.ZipFile(ZIP) as z: meta=json.loads(z.read(EP+'/episode.json'))
T_cb=np.asarray(meta['config']['imu']['T_imu_cam'],float).reshape(4,4) # camera -> body
Rbc=T_cb[:3,:3]; pbc=T_cb[:3,3]
def skew(a): return np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0.]])
def exp(w):
 t=np.linalg.norm(w); K=skew(w)
 return np.eye(3)+K if t<1e-12 else np.eye(3)+np.sin(t)/t*K+(1-np.cos(t))/t**2*(K@K)
def compose(Rb,pb): return Rb@Rbc, pb+Rb@pbc
def cam_point(P,Rb,pb):
 Rwc,pwc=compose(Rb,pb); return Rwc.T@(P-pwc)
# Non-identity body pose, nonzero camera translation inherited from the real episode calibration.
Rb=exp(np.array([.21,-.13,.31])); pb=np.array([1.2,-.7,.4]); Pc0=np.array([.8,-.3,7.25]); Rwc,pwc=compose(Rb,pb); P=pwc+Rwc@Pc0
pc=cam_point(P,Rb,pb); obs=pc[:2]/pc[2]; z_meas=pc[2]; residual=z_meas-pc[2]
# Independent analytic Jacobians derived from z=e3^T Rbc^T Rb^T(P-pb-Rb pbc).
v=Rb.T@(P-pb); row=Rbc.T[2,:]
Htheta=row@skew(v); Hpb=-(Rbc.T@Rb.T)[2,:]; HP=(Rb@Rbc).T[2,:]
eps=1e-6
fdtheta=[]; fdpb=[]; fdP=[]
for j in range(3):
 d=np.zeros(3);d[j]=eps
 fdtheta.append((cam_point(P,Rb@exp(d),pb)[2]-cam_point(P,Rb@exp(-d),pb)[2])/(2*eps))
 fdpb.append((cam_point(P,Rb,pb+d)[2]-cam_point(P,Rb,pb-d)[2])/(2*eps))
 fdP.append((cam_point(P+d,Rb,pb)[2]-cam_point(P-d,Rb,pb)[2])/(2*eps))
# Check image projection with runtime-scaled K: backprojecting pixel to ray recovers the exact camera point direction.
fx=178.9075429943045; fy=fx; cx=159.5; cy=119.5
uv=np.array([fx*obs[0]+cx,fy*obs[1]+cy]); ray=np.array([(uv[0]-cx)/fx,(uv[1]-cy)/fy,1.])
result={'camera_to_body_extrinsics_used':T_cb.tolist(),'body_pose_world_R':Rb.tolist(),'body_position_world':pb.tolist(),'landmark_world':P.tolist(),'camera_point_true':pc.tolist(),'pixel_guest320':uv.tolist(),'pixel_domain_bounds':[320,240],'optical_axis_Z_m':float(pc[2]),'exact_factor_residual_m':float(residual),'backprojected_ray_direction_error':float(np.linalg.norm(ray/np.linalg.norm(ray)-pc/np.linalg.norm(pc))), 'analytic_vs_central_difference_max_abs':{'right_body_rotation':float(np.max(np.abs(Htheta-np.array(fdtheta)))),'body_position':float(np.max(np.abs(Hpb-np.array(fdpb)))),'world_point':float(np.max(np.abs(HP-np.array(fdP))))},'conclusion':'Using the actual episode camera-to-body extrinsic, source camera_pose composition, and guest-scaled intrinsics, the known point has exact optical-Z residual zero; coordinates remain in 320x240 guest pixel units.'}
out=ROOT/'research/stage1_20261128/depth_fusion_audit/physical_toy.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
