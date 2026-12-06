"""Small synthetic contract gates. Run with teacher Python from project root."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'stage2_translation_full'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import adapter

def shard():
 rng=np.random.default_rng(42); nframes=3; n=2
 a={'images0':rng.integers(0,256,(nframes,96,128),dtype=np.uint8),
 'input_frame_index_a':np.array([0,1]),'input_frame_index_b':np.array([1,2]),
 'input_horizon_frames':np.array([5,5]),'input_duration_s':np.array([.25,.25]),
 'input_endpoint_times_s':np.array([[0.,.25],[.25,.5]]),
 'input_imu_summary_mean_std':rng.normal(size=(n,12)).astype(np.float32),
 'input_gyro_prefix_rotation_body':np.tile(np.eye(3),(nframes,1,1)),
 'calibration_K_128':np.array([[100.,0,63.5],[0,100.,47.5],[0,0,1.]]),
 'calibration_T_body_camera':np.eye(4), 'label_gt_body_displacement_m':np.zeros((n,3),np.float32)}
 return a

def test_label_blind():
 a=shard(); p0=adapter.causal_pair_inputs(a,0); q0=adapter.row_hash(p0)
 # A target-bearing shard changes only targets; input construction doesn't inspect them.
 b=dict(a); b['label_gt_body_displacement_m']=np.full((2,3),999.); b['poses_world']=np.full((3,7),999.)
 p1=adapter.causal_pair_inputs(b,0)
 assert q0==adapter.row_hash(p1)
 class Guard(dict):
  def __getitem__(self,k):
   if 'label' in k or 'pose' in k: raise AssertionError('forbidden target/pose access')
   return super().__getitem__(k)
 guarded=Guard(a); adapter.causal_pair_inputs(guarded,0)

def test_contracts():
 a=shard(); p=adapter.causal_pair_inputs(a,0)
 assert p['frame_pair']==[0,5] and p['raw_indices']==[0,5] and p['cache_indices']==[0,1] and p['timestamps_s']==[0.,.25]
 assert np.allclose(adapter.body_displacement_from_world([1,2,3],[2,2,3],np.eye(3)),[1,0,0])
 assert np.allclose(adapter.resize_K(a['calibration_K_128']),[[50,0,31.5],[0,50,23.5],[0,0,1]])
 m=adapter.fusion_adapter([1,2,3]); assert m['covariance_status']=='uncalibrated_initial_heuristic'
 fused=adapter.propagate_local_state([0,0,0],np.eye(3),np.eye(3),m)
 assert np.allclose(fused['position_world'],[1,2,3]) and fused['fusion_status']=='local_relative_translation_propagation'
 bad=dict(a); bad['input_frame_index_b']=np.array([2,2])
 try: adapter.causal_pair_inputs(bad,0)
 except ValueError: pass
 else: raise AssertionError('nearest/non-exact endpoint accepted')

def test_packing_and_parity():
 import torch
 from training import make_batch, resize_intrinsics, base_features
 from training_model import integrate_body_rotation
 a=shard(); p=adapter.causal_pair_inputs(a,0)
 norm={'aux_mean':np.zeros(19,np.float32),'aux_std':np.ones(19,np.float32),'label_mean':np.zeros(3,np.float32),'label_std':np.ones(3,np.float32)}
 x,aux=adapter.make_input_batch(torch,[p],norm)
 class Store:
  def get(self,r): return a
 store=Store(); store.require_gyro_prefix=True
 xx,aa,_=make_batch(torch,store,[{'id':'synthetic'}],np.array([[0,0]]),norm,'cpu')
 assert torch.allclose(x,xx,atol=2e-6,rtol=0),float((x-xx).abs().max())
 assert torch.allclose(aux,aa,atol=1e-6,rtol=0)

if __name__=='__main__':
 test_label_blind(); test_contracts(); test_packing_and_parity(); print('adapter synthetic gates passed')
