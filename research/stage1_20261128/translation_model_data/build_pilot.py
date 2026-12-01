#!/usr/bin/env python3
"""Audit local motion caches and build finite-displacement examples when pose data exists.

Current net cache schema stores 0.25 s image/IMU windows but no GT trajectory or
timestamps. This script deliberately emits no examples unless the required
trajectory fields are present; instantaneous velocity is never used as a label.
"""
import hashlib, json, sys, zipfile
from pathlib import Path
import numpy as np

ROOT = Path('/data/backups/rganapa/Sebastian/gen3/agents/net/cache')
OUT = Path(__file__).resolve().parent
REQUIRED = ('timestamp_s', 'position_world_m', 'rotation_world_body')
OPTIONAL_INPUTS = ('exposure_s', 'imu_timestamp_s', 'imu_accel_body', 'imu_gyro_body')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def inspect(split):
    files=sorted((ROOT/split).glob('*.npz')); rows=[]; key_counts={}; examples=0; missing={}
    # Three deterministic cache representatives keep this strictly read-only and
    # avoid unpacking the 53 GB image collection just to learn the schema.
    selected=files[:1]+files[len(files)//2:len(files)//2+1]+files[-1:]
    for p in selected:
        with zipfile.ZipFile(p) as z:
            keys={Path(n).stem for n in z.namelist() if n.endswith('.npy')}
        for k in keys: key_counts[k]=key_counts.get(k,0)+1
        absent=[k for k in REQUIRED if k not in keys]
        for k in absent: missing[k]=missing.get(k,0)+1
        rows.append({'id':p.stem,'sha256':sha(p),'keys':sorted(keys),'missing_required':absent})
        if not absent:
            with np.load(p, allow_pickle=False) as z: examples += len(z['timestamp_s'])
    return rows,key_counts,missing,examples,len(files)

def relative_body_displacement(p_a, R_world_body_a, p_b):
    """Finite GT displacement, expressed in body frame at a; no velocity proxy."""
    return np.asarray(R_world_body_a).T @ (np.asarray(p_b)-np.asarray(p_a))

def make_model():
    import torch
    from torch import nn
    class RelativeMotionNet(nn.Module):
        """Small image-pair + causal IMU-window model; outputs 3D finite displacement."""
        def __init__(self):
            super().__init__()
            self.image=nn.Sequential(nn.Conv2d(2,8,5,2,2),nn.ReLU(),nn.Conv2d(8,16,3,2,1),nn.ReLU(),
                                     nn.Conv2d(16,24,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
            self.imu=nn.Sequential(nn.Linear(12,32),nn.ReLU())
            self.head=nn.Sequential(nn.Linear(56,48),nn.ReLU(),nn.Linear(48,3))
        def forward(self, pair, imu_summary): return self.head(torch.cat([self.image(pair),self.imu(imu_summary)],dim=1))
    return RelativeMotionNet

def main():
    splits={}
    for s in ('train','val'):
        rows,keys,missing,n,count=inspect(s); splits[s]={'files':count,'representative_files':len(rows),'keys_per_file':keys,'missing_required_sample_counts':missing,
          'potential_examples_if_schema_supported':n,'files_receipts':rows}
    train_ids={p.stem for p in (ROOT/'train').glob('*.npz')}; val_ids={p.stem for p in (ROOT/'val').glob('*.npz')}
    overlap=train_ids & val_ids
    result={'status':'blocked_missing_ground_truth_trajectory_and_timestamps','split_identity':'existing net/cache/train vs net/cache/val; flight IDs checked exactly',
      'train_val_id_overlap':sorted(overlap),'protected_test745_accessed':False,'velocity_times_dt_labels_used':False,
      'finite_horizons_s':[0.25,0.5],'label_definition':'R_world_body(t0).T @ (p_world(t1)-p_world(t0)); camera variant requires calibrated Tbc lever arm at both endpoints',
      'time_alignment':'exposure-midpoint image timestamps and IMU timestamps required; choose nearest GT poses at t0/t1 with explicit tolerance',
      'causal_inputs':'image pair ending at t1; IMU samples only in [t0,t1], with endpoint timestamps/masks; no future measurements',
      'required_fields':list(REQUIRED),'optional_input_fields':list(OPTIONAL_INPUTS),'splits':splits,
      'actual_examples_written':0,'shard':'none: exact finite labels cannot be formed from current cache schema',
      'cache_root':str(ROOT),'cache_key_receipt':'representative archive SHA256 and key inventories in this JSON; all filenames counted for split identity',
      'builder_sha256':sha(Path(__file__))}
    result['train_val_id_overlap_count']=len(overlap)
    result['model_smoke']={'status':'not_run'}
    try:
        import torch
        Net=make_model(); net=Net(); x=torch.randn(4,2,96,128); imu=torch.randn(4,12); target=torch.randn(4,3)
        pred=net(x,imu); loss=((pred-target)**2).mean(); loss.backward()
        result['model_smoke']={'status':'passed_synthetic_forward_backward_only','input_shapes':[[4,2,96,128],[4,12]],'output_shape':list(pred.shape),'loss_finite':bool(torch.isfinite(loss).item()),'actual_data_or_training_used':False}
    except Exception as e: result['model_smoke']={'status':'failed','error':repr(e)}
    (OUT/'status.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('status','train_val_id_overlap_count','actual_examples_written','model_smoke')},indent=2))
if __name__=='__main__': main()
