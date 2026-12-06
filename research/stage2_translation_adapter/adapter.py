#!/usr/bin/env python3
"""Causal finite-relative translation adapter and label-blind inference helpers.

Inputs are endpoint pixels, calibration, causal sensor prefix/summary and timestamps.
No target/pose field is accessed by build_input_batch. Covariance is an explicit
initial heuristic and is not claimed to be calibrated.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

H,W=48,64

def sha256_file(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def resize_K(K):
 K=np.asarray(K,dtype=np.float64).copy()
 if K.shape==(4,):
  fx,fy,cx,cy=K; K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
 K[0,0]*=.5; K[1,1]*=.5
 K[0,2]=(K[0,2]+.5)*.5-.5; K[1,2]=(K[1,2]+.5)*.5-.5
 return K

def causal_pair_inputs(a,j):
 """Return frame identity and allowed raw inputs; deliberately never reads labels/poses."""
 h=int(a['input_horizon_frames'][j]); ia=int(a['input_frame_index_a'][j]); ib=int(a['input_frame_index_b'][j])
 if h not in (5,10) or ib<=ia: raise ValueError('invalid exact finite horizon')
 if (ib-ia)*5 != h: raise ValueError(f'exact raw endpoint stride mismatch: {(ib-ia)*5} vs {h}')
 if 'input_endpoint_times_s' not in a: raise ValueError('endpoint timestamps missing')
 prefix=a.get('input_gyro_prefix_rotation_body')
 if prefix is None: raise ValueError('causal prefix rotations required; no pose-derived fallback')
 Rb01=np.asarray(prefix[ia]).T @ np.asarray(prefix[ib])
 T=np.asarray(a['calibration_T_body_camera']); Rbc=T[:3,:3]
 times=np.asarray(a['input_endpoint_times_s'][j],dtype=float).reshape(2)
 if not np.isfinite(times).all() or not times[1]>times[0]: raise ValueError('invalid endpoint timestamps')
 return {'frame_pair':[ia*5,ib*5], 'cache_indices':[ia,ib], 'horizon_frames':h, 'timestamps_s':times.tolist(),
         'image_a':a['images0'][ia], 'image_b':a['images0'][ib], 'K128':np.asarray(a['calibration_K_128']), 'T_body_camera':T,
         'R_camera0_camera1':Rbc.T @ Rb01 @ Rbc,
         'imu_summary':np.asarray(a['input_imu_summary_mean_std'][j]), 'duration_s':float(a['input_duration_s'][j]),
         'raw_indices': [ia*5,ib*5]}

def make_input_batch(torch, pairs, norm, device='cpu'):
 """Mirror full trainer's 5-plane canonical preprocessing, without target reads."""
 import torch.nn.functional as F
 ims0=np.asarray([p['image_a'] for p in pairs],np.uint8); ims1=np.asarray([p['image_b'] for p in pairs],np.uint8)
 x0=torch.from_numpy(ims0[:,None].copy()).to(device=device,dtype=torch.float32)/255.
 x1=torch.from_numpy(ims1[:,None].copy()).to(device=device,dtype=torch.float32)/255.
 x0=F.interpolate(x0,size=(H,W),mode='bilinear',align_corners=False); x1=F.interpolate(x1,size=(H,W),mode='bilinear',align_corners=False)
 yy,xx=torch.meshgrid(torch.arange(H,device=device,dtype=torch.float32),torch.arange(W,device=device,dtype=torch.float32),indexing='ij')
 rots=[]; cals=[]; aux=[]
 for p in pairs:
  K=resize_K(p['K128']); cals.append([K[0,0],K[1,1],K[0,2],K[1,2]]); rots.append(p['R_camera0_camera1'])
  h=p['horizon_frames']; k=p['K128'];
  if np.asarray(k).shape==(4,): fx,fy,cx,cy=k
  else: fx,fy,cx,cy=k[0,0],k[1,1],k[0,2],k[1,2]
  intr=[fx/128.,fy/96.,cx/128.,cy/96.]
  feat=np.r_[p['imu_summary'],p['duration_s'],float(h==5),float(h==10),intr]
  aux.append((feat-norm['aux_mean'])/norm['aux_std'])
 cal=torch.as_tensor(np.asarray(cals,np.float32),device=device); rot=torch.as_tensor(np.asarray(rots,np.float32),device=device)
 fx,fy,cx,cy=(cal[:,i,None,None] for i in range(4)); rx=(xx[None]-cx)/fx; ry=(yy[None]-cy)/fy
 rays=torch.stack((rx,ry,torch.ones_like(rx)),dim=1); src=torch.bmm(rot.transpose(1,2),rays.flatten(2)).reshape(-1,3,H,W)
 z=src[:,2]; sx=fx*src[:,0]/z.clamp_min(1e-8)+cx; sy=fy*src[:,1]/z.clamp_min(1e-8)+cy
 valid=(z>1e-8)&(sx>=0)&(sx<=W-1)&(sy>=0)&(sy<=H-1)
 grid=torch.stack((2*sx/(W-1)-1,2*sy/(H-1)-1),dim=-1); grid=torch.nan_to_num(grid,nan=2.,posinf=2.,neginf=-2.)
 warped=F.grid_sample(x1,grid,mode='bilinear',padding_mode='zeros',align_corners=True)
 x0=(x0-x0.mean((2,3),keepdim=True))/(x0.std((2,3),keepdim=True,unbiased=False)+5/255)
 m=valid[:,None].to(x0.dtype); cnt=m.sum((2,3),keepdim=True).clamp_min(1); wm=(warped*m).sum((2,3),keepdim=True)/cnt
 wv=(((warped-wm)*m).square().sum((2,3),keepdim=True)/cnt).sqrt(); warped=(warped-wm)/(wv+5/255)*m
 packed=torch.cat((x0,warped,m,rx[:,None],ry[:,None]),1)
 return packed,torch.as_tensor(np.asarray(aux,np.float32),device=device)

def body_displacement_from_world(p0,p1,R_world_body0):
 """Canonical h=Rref.T(pcur-pref), in older body frame."""
 return np.asarray(R_world_body0).T @ (np.asarray(p1)-np.asarray(p0))

def fusion_adapter(prediction, covariance=None, *, heuristic_sigma_m=0.35):
 """Local one-measurement fusion API; uncertainty is explicitly heuristic."""
 p=np.asarray(prediction,dtype=float).reshape(3)
 C=np.asarray(covariance,dtype=float) if covariance is not None else np.eye(3)*heuristic_sigma_m**2
 if C.shape!=(3,3) or not np.isfinite(C).all(): raise ValueError('covariance must be finite 3x3')
 return {'displacement_body_m':p,'covariance_body_m2':C,'covariance_status':'caller-supplied' if covariance is not None else 'uncalibrated_initial_heuristic'}

def propagate_local_state(position_world, covariance_world, R_world_body, measurement):
 """Apply a body-relative displacement to a local diagnostic position state."""
 p=np.asarray(position_world,dtype=float).reshape(3); P=np.asarray(covariance_world,dtype=float).reshape(3,3)
 R=np.asarray(R_world_body,dtype=float).reshape(3,3)
 z=np.asarray(measurement['displacement_body_m'],dtype=float).reshape(3)
 Cb=np.asarray(measurement['covariance_body_m2'],dtype=float).reshape(3,3)
 if not np.isfinite(np.r_[p,P.ravel(),R.ravel(),z,Cb.ravel()]).all(): raise ValueError('nonfinite local fusion input')
 # This adapter performs local dead-reckoning propagation only; it does not
 # claim an external observation update or a globally consistent pose graph.
 return {'position_world':p+R@z,'covariance_world':P+R@Cb@R.T,
         'fusion_status':'local_relative_translation_propagation'}

def row_hash(pair):
 h=hashlib.sha256()
 for key in ('image_a','image_b','K128','T_body_camera','R_camera0_camera1','imu_summary'):
  h.update(np.ascontiguousarray(pair[key]).tobytes())
 h.update(json.dumps([pair['frame_pair'],pair['horizon_frames'],pair['duration_s'],pair['timestamps_s']],sort_keys=True).encode())
 return h.hexdigest()

def write_predictions(path, rows, checkpoint_hash):
 """Persist causal predictions with exact endpoint IDs and hashes; refuses substitutions."""
 seen=set()
 for r in rows:
  key=(r['flight_id'],tuple(r['raw_indices']),int(r['horizon_frames']))
  if key in seen: raise ValueError(f'duplicate frame pair {key}')
  seen.add(key)
  if r['frame_pair'] != r['raw_indices']: raise ValueError('endpoint ID mismatch')
 out={'schema':'causal-finite-relative-translation-v1','checkpoint_sha256':checkpoint_hash,'rows':rows}
 Path(path).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
