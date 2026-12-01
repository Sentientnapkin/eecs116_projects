#!/usr/bin/env python3
"""Reconstruct all causal K5 pairs from original archive; separate interpolated truth."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[3];SEB=ROOT.parent
sys.path[:0]=[str(ROOT/'research/stage2_translation_adapter'),str(ROOT/'research/single_model/learned_c'),str(ROOT/'research/single_model/learned'),'/dev/shm/sebastian-vio/viobench']
import adapter
from prep2 import gray128
from prep import exp_rot
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import interpolate_poses,poses_to_matrices
import torch
ap=argparse.ArgumentParser();ap.add_argument('--flight',required=True);a=ap.parse_args();torch.set_num_threads(1)
archive=SEB/'gen3/out/keep'/f'{a.flight}.zip';ep=read_episode(archive,frames='lazy');tt=np.asarray(ep.frame_times);imu=ep.imu;gt=ep.ground_truth
assert len(tt)==1200 and tt[0]>=gt[0,0] and tt[-1]<=gt[-1,0]
frames=np.stack([gray128(ep.frames[i]) for i in range(len(tt))]);cached=np.load(SEB/'gen3/agents/net/cache/val'/f'{a.flight}.npz');assert np.array_equal(frames[::5],cached['frames0'])
dt=np.diff(imu[:,0],prepend=imu[0,0]-.005);dR=exp_rot(imu[:,4:7]*dt[:,None]);Rc=np.empty_like(dR);cur=np.eye(3)
for i in range(len(dR)):cur=cur@dR[i];Rc[i]=cur
idx=np.searchsorted(imu[:,0],tt+1e-6,side='right')-1;prefix=Rc[idx].astype(np.float32); assert np.array_equal(prefix[::5],cached['Rcum0'])
K=cached['K'];T=cached['Tbc'];Rbc=T[:3,:3];poses=poses_to_matrices(interpolate_poses(gt[:,0],gt[:,1:8],tt));near=np.min(np.abs(gt[:,0,None]-tt[None,:]),axis=0)
ckpath=ROOT/'research/translation_epoch74_vsc/checkpoint/epoch74.pt';digest=hashlib.sha256(ckpath.read_bytes()).hexdigest();assert digest=='abc342aa87ad6cbc1d4f3bd6f5fa65834179a49a15a005a3f62a438986ad095e'
ck=torch.load(ckpath,map_location='cpu',weights_only=False);spec=importlib.util.spec_from_file_location('model',ROOT/'research/stage2_translation_full/training_model.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);model=mod.build_model(torch);model.load_state_dict(ck['model']);model.eval();norm=ck['normalization'];pairs=[];truth=[]
for i in range(len(tt)-5):
 j=i+5;sample=imu[(imu[:,0]>=tt[i])&(imu[:,0]<=tt[j])];assert len(sample)>=2 and abs(tt[j]-tt[i]-.25)<.005
 summ=np.r_[sample[:,1:7].mean(0),sample[:,1:7].std(0)].astype(np.float32);rot=prefix[i].T@prefix[j]
 pairs.append({'frame_pair':[i,j],'cache_indices':[i,j],'raw_indices':[i,j],'horizon_frames':5,'timestamps_s':[float(tt[i]),float(tt[j])],'image_a':frames[i],'image_b':frames[j],'K128':K,'T_body_camera':T,'R_camera0_camera1':Rbc.T@rot@Rbc,'imu_summary':summ,'duration_s':float(np.float32(tt[j]-tt[i]))})
 truth.append(poses[i,:3,:3].T@(poses[j,:3,3]-poses[i,:3,3]))
rows=[]
for lo in range(0,len(pairs),24):
 batch=pairs[lo:lo+24];x,aux=adapter.make_input_batch(torch,batch,norm,'cpu')
 with torch.inference_mode(): pred=model(x,aux).cpu().numpy()*norm['label_std']+norm['label_mean']
 for n,(p,y) in enumerate(zip(batch,pred),lo):rows.append({'anchor_frame':n,'endpoint_frame':n+5,'anchor_time_s':p['timestamps_s'][0],'endpoint_time_s':p['timestamps_s'][1],'prediction_body_m':y.tolist(),'interpolated_gt_body_m':truth[n].tolist(),'input_sha256':adapter.row_hash(p)})
# Compare all previously exported grid predictions and labels, allowing storage float rounding.
old=json.loads((ROOT/'research/translation_epoch74_vsc/evaluation/original24_predictions.json').read_text());ref=[r for r in old['rows'] if r['flight_id']==a.flight and r['horizon_frames']==5];delta=np.array([np.array(rows[r['raw_indices'][0]]['prediction_body_m'])-r['prediction_body_m'] for r in ref]);recs=json.loads((ROOT/'research/stage2_translation_512_evaluation/artifacts/512/records/original24_records.json').read_text());z=np.load(next(r['path'] for r in recs if r['id']==a.flight));lut={(int(x)*5,int(y)*5):i for i,(x,y) in enumerate(zip(z['input_frame_index_a'],z['input_frame_index_b']))};drift=np.array([np.asarray(rows[r['raw_indices'][0]]['interpolated_gt_body_m'])-z['label_gt_body_displacement_m'][lut[tuple(r['raw_indices'])]] for r in ref]);
out={'schema':'epoch74-dense-k5-v1','flight':a.flight,'archive':str(archive),'checkpoint_sha256':digest,'frames':len(tt),'rows':rows,'checks':{'phase0_images_exact':True,'phase0_gyro_prefix_exact':True,'previous_grid_count':len(ref),'prediction_max_abs_difference_m':float(abs(delta).max()),'cached_label_max_abs_difference_m':float(abs(drift).max()),'cached_label_rms_difference_m':float(np.sqrt(np.mean(drift**2))),'gt_nearest_sample_max_offset_s':float(near.max()),'gt_max_sample_interval_s':float(np.diff(gt[:,0]).max())}}
(H/f'{a.flight}_dense.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(a.flight,json.dumps(out['checks']),flush=True)
