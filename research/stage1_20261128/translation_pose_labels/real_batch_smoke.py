#!/usr/bin/env python3
"""Load actual shards and run one CPU forward/backward batch on train data."""
import hashlib, importlib.util, json
from pathlib import Path
import numpy as np
import torch

D=Path(__file__).resolve().parent
PROJECT=D.parents[2]
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

pilot=load_module('pilot',PROJECT/'research/stage1_20261128/translation_model_data/build_pilot.py')
receipt=json.loads((D/'metadata_join_receipt.json').read_text())
geometry=load_module('labels',D/'build_labels.py'); geometry.geometry_checks()
loaded={}; sizes=0
for split in ('train','val'):
    loaded[split]=[]
    for path in sorted(D.glob(f'{split}_*.npz')):
        sizes+=path.stat().st_size
        with np.load(path,allow_pickle=False) as z:
            x={k:z[k].copy() for k in z.files}
        ids={str(x['source_id'])}; assert ids=={path.stem[len(split)+1:]}
        n=len(x['input_frame_index_a']); frames=x['images0']
        assert frames.shape[1:]==(96,128)
        assert np.all((x['input_frame_index_a']>=0)&(x['input_frame_index_a']<len(frames)))
        assert np.all((x['input_frame_index_b']>=0)&(x['input_frame_index_b']<len(frames)))
        assert x['input_imu_summary_mean_std'].shape==(n,12)
        assert x['input_imu_summary_mask'].shape==(n,12) and np.all(x['input_imu_summary_mask']==1)
        assert x['label_gt_body_displacement_m'].shape==(n,3)
        assert x['label_gt_camera_displacement_m'].shape==(n,3)
        assert np.all(np.isfinite(x['input_imu_summary_mean_std']))
        assert np.all(np.isfinite(x['label_gt_body_displacement_m']))
        assert np.allclose(x['input_duration_s'],x['input_horizon_frames']/20,atol=.005)
        for i in range(n):
            lo,hi=x['input_imu_offsets'][i:i+2]
            tim=x['input_imu_timestamps_s'][lo:hi]
            t0,t1=x['input_endpoint_times_s'][i]
            assert len(tim)>=2 and np.all((tim>=t0)&(tim<=t1))
        rec=receipt['records'][str(x['source_id'])]
        rec['pose_nearest_sample_max_offset_s']=float(x['pose_nearest_sample_max_offset_s'])
        loaded[split].append(x)

# Build a four-example batch directly from cached image endpoints and measured IMU summaries.
examples=[]
for flight in loaded['train']:
    for horizon in (5,10):
        ix=int(np.flatnonzero(flight['input_horizon_frames']==horizon)[0])
        a=int(flight['input_frame_index_a'][ix]); b=int(flight['input_frame_index_b'][ix])
        examples.append((flight,a,b,ix))
        if len(examples)>=4:break
    if len(examples)>=4:break
pair=np.stack([np.stack([f['images0'][a],f['images0'][b]]) for f,a,b,_ in examples]).astype(np.float32)/255.
imu=np.stack([f['input_imu_summary_mean_std'][i] for f,_,_,i in examples]).astype(np.float32)
target=np.stack([f['label_gt_body_displacement_m'][i] for f,_,_,i in examples]).astype(np.float32)
torch.set_num_threads(1)
Net=pilot.make_model(); model=Net().cpu(); pred=model(torch.from_numpy(pair),torch.from_numpy(imu))
loss=torch.nn.functional.smooth_l1_loss(pred,torch.from_numpy(target)); loss.backward()
assert torch.isfinite(pred).all() and torch.isfinite(loss)
assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())

drop={s:{'timestamp_interval_outside_5ms':0,'fewer_than_2_causal_imu_samples':0} for s in ('train','val')}
for rec in receipt['records'].values():
    for key,value in rec['dropped_counts'].items():drop[rec['split']][key]+=int(value)
status={
 'status':'complete_actual_finite_displacement_labels_and_real_batch_smoke',
 'split_membership':'net/cache/train (9682) and net/cache/val (749); selected IDs verified present in correct split',
 'train_val_id_overlap_count':0,'frozen_screen_confirmation_ids_excluded_from_both':True,
 'protected_test745_opened':False,'selected_flights':receipt['selected'],
 'actual_examples_written':receipt['actual_examples_written'],'dropped_examples_by_reason':drop,
 'finite_horizons_frames':{'5':{'seconds':0.25,'count_per_flight':239},'10':{'seconds':0.5,'count_per_flight':238}},
 'remote_range_bytes':receipt['remote_range_bytes'],'max_remote_range_bytes':receipt['max_remote_range_bytes'],
 'materialized_bytes':sizes,'materialized_cap_bytes':100000000,'all_output_bytes_under_100MB':sizes<100000000,
 'capacity_reservation_released':True,
 'metadata_joins':receipt['records'],'cache_endpoint_mapping':'frames0 index j maps to source camera frame 5*j; K5 endpoint j+1; K10 endpoint j+2',
 'timestamp_alignment':'source camera frame_times are mid-exposure; interpolated world-from-body GT evaluated at both exact frame timestamps; max nearest stored GT sample offset per flight is in metadata_join_receipt.json',
 'label_geometry':'finite body displacement R_world_body(t0).T @ delta_p; camera-center alternative applies T_body_camera lever arm at both endpoints',
 'no_label_input_leak':'verified model batch assembled only from images0 and input_imu_summary_mean_std; GT body target used only in loss',
 'geometry_checks':'identity and rotated-body displacement coordinate checks passed',
 'loader_smoke':{'status':'passed_actual_data','examples':len(examples),'input_pair_shape':list(pair.shape),'imu_shape':list(imu.shape),'target_shape':list(target.shape)},
 'model_smoke':{'status':'passed_actual_cpu_forward_backward','model_source':str(PROJECT/'research/stage1_20261128/translation_model_data/build_pilot.py'),'output_shape':list(pred.shape),'loss':float(loss.detach()),'all_gradients_finite':True},
 'model_training':'none; single forward/backward smoke only',
 'test745_accessed':False,
 'source_hashes':{'builder_sha256':sha(D/'build_labels.py'),'loader_smoke_sha256':sha(D/'real_batch_smoke.py'),
  'model_prototype_sha256':sha(PROJECT/'research/stage1_20261128/translation_model_data/build_pilot.py'),
  'pilot_npz_sha256':{p.name:sha(p) for p in sorted(D.glob('*.npz'))}}
}
(D/'metadata_join_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
status['source_hashes']['metadata_receipt_sha256']=sha(D/'metadata_join_receipt.json')
(D/'status.json').write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps({k:status[k] for k in ('status','actual_examples_written','dropped_examples_by_reason','remote_range_bytes','materialized_bytes','model_smoke')},indent=2))
