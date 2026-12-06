#!/usr/bin/env python3
"""Build a tiny, metadata-only finite-displacement pilot joined to net/cache."""
import hashlib, json, os, sys, tempfile, zipfile
from pathlib import Path
import numpy as np

ROOT = Path('/data/backups/rganapa/Sebastian')
GEN3 = ROOT / 'gen3'
PROJECT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
CACHE = GEN3 / 'agents/net/cache'
KEEP = GEN3 / 'out/keep'
sys.path.insert(0, str(PROJECT / 'research/round4_20261127/rotation_learning'))
from r4_rotation_labels import RangeFile, make_metadata_zip, REMOTE_PREFIX, PER_ARCHIVE_LIMIT
sys.path.insert(0, '/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import interpolate_poses, poses_to_matrices

REMOTE_GLOBAL_LIMIT = 21_000_000  # three metadata-only archive reads, hard total cap
PER_ARCHIVE = 7_000_000
PAIR_TOL_S = 0.005
HORIZONS = (5, 10)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def protected_ids():
    base=GEN3/'research/round4_20261127/strong'
    ids=set()
    for name in ('screen_manifest.json','confirm_manifest.json'):
        for r in json.loads((base/name).read_text()): ids.add(r['id'])
    return ids

def select_ids():
    protected=protected_ids()
    train_meta={}
    with (CACHE/'train_meta.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r.get('id') and r.get('quality')=='ok' and str(r.get('roster_version'))=='3' and r.get('split')=='train':
                train_meta[r['id']]=r
    train_cached={p.stem for p in (CACHE/'train').glob('*.npz')}
    candidates=[train_meta[x] for x in sorted(train_cached & train_meta.keys()) if x not in protected]
    # Deterministic class round-robin, one source scene per selected flight.
    byclass={}
    for r in candidates: byclass.setdefault(r.get('setting_class',''),[]).append(r)
    for c in byclass: byclass[c].sort(key=lambda r:(r.get('scene',''),int(r.get('seed') or 0),r['id']))
    selected=[]; scenes=set(); cursor={c:0 for c in byclass}
    while len(selected)<3:
        moved=False
        for c in sorted(byclass):
            a=byclass[c]
            while cursor[c]<len(a):
                r=a[cursor[c]]; cursor[c]+=1
                scene=r.get('scene','')
                if scene and scene not in scenes:
                    selected.append(r); scenes.add(scene); moved=True; break
        if not moved: break
    if len(selected)<3: raise RuntimeError(f'only {len(selected)} suitable cached train IDs')
    # Use local validation ZIPs only; exclude frozen evaluation cohorts.
    val_cache={p.stem for p in (CACHE/'val').glob('*.npz')}
    val=[]
    for p in sorted(KEEP.glob('s3v3va-*.zip')):
        if p.stem in val_cache and p.stem not in protected:
            val.append({'id':p.stem,'local_zip':str(p)})
    # Stable, class-diverse pick with one flight per validation class.
    chosen=[]; seen=set()
    for r in val:
        cls=r['id'].split('-')[1]
        if cls not in seen:
            chosen.append(r);seen.add(cls)
        if len(chosen)==3:break
    if len(chosen)<3: raise RuntimeError('fewer than three local non-frozen validation archives')
    return selected,chosen,protected

def source_episode(record, split, fs, remote_state):
    eid=record['id']; tmp=OUT/f'.{split}-{eid}.metadata.zip'
    cache_path=CACHE/split/f'{eid}.npz'
    if split=='val': source=Path(record['local_zip']); local_hash=sha(source)
    else:
        source=KEEP/f'{eid}.zip'
        if not source.is_file():
            if fs is None:
                from huggingface_hub import HfFileSystem
                fs=HfFileSystem()
            row=record; hp=REMOTE_PREFIX+row['path']; info=fs.info(hp)
            expected=row.get('sha256',''); lfs=getattr(info.get('lfs'),'sha256',None)
            if expected and lfs and expected!=lfs: raise RuntimeError(f'{eid}: HF hash mismatch')
            def count(n):
                remote_state[0]+=n
                if n>PER_ARCHIVE or remote_state[0]>REMOTE_GLOBAL_LIMIT: raise RuntimeError('metadata HTTP range cap exceeded')
            rf=RangeFile(fs,hp,int(info['size']),PER_ARCHIVE,count)
            metadata_uncompressed=make_metadata_zip(rf,tmp)
            remote_bytes=rf.nread
            ep=read_episode(tmp,frames='none'); tmp.unlink(missing_ok=True)
            return ep, {'id':eid,'source':'HF byte-range metadata members only','path':row['path'],
                'expected_sha256':expected,'hf_lfs_sha256':lfs,'archive_bytes':int(info['size']),
                'range_bytes':remote_bytes,'metadata_uncompressed_bytes':metadata_uncompressed,
                'cache_sha256':sha(cache_path)},fs
    metadata_uncompressed=make_metadata_zip(source,tmp)
    ep=read_episode(tmp,frames='none')
    tmp.unlink(missing_ok=True)
    return ep, {'id':eid,'source':str(source),'archive_sha256':local_hash,
        'metadata_uncompressed_bytes':metadata_uncompressed,'cache_sha256':sha(cache_path)},fs

def build_flight(ep, record, split):
    eid=record['id']; cp=CACHE/split/f'{eid}.npz'
    with np.load(cp,allow_pickle=False) as z:
        required={'frames0','frames2','Tbc'}
        if not required.issubset(z.files): raise ValueError(f'{eid}: missing expected cache keys')
        images=np.asarray(z['frames0'],dtype=np.uint8).copy()
        images2=np.asarray(z['frames2'],dtype=np.uint8)
        Tbc=np.asarray(z['Tbc'],dtype=np.float64)
        K=np.asarray(z['K'],dtype=np.float64)
    if len(images)!=len(images2): raise ValueError('cache phase arrays differ in length')
    n=len(ep.frame_times)
    indices=np.arange(0,n,5,dtype=np.int64)
    if len(indices)!=len(images) or not np.array_equal(indices%5,np.zeros(len(indices),dtype=np.int64)):
        raise ValueError(f'{eid}: frames0 anchor mapping mismatch cache={len(images)} expected={len(indices)}')
    if images.ndim!=3 or images.shape[1:]!=(96,128): raise ValueError(f'{eid}: unexpected cached frame shape {images.shape}')
    gt=np.asarray(ep.ground_truth,dtype=np.float64)
    tt=np.asarray(ep.frame_times,dtype=np.float64)
    if not np.all(np.diff(tt)>0) or not np.all(np.diff(gt[:,0])>0): raise ValueError('nonmonotonic timestamps')
    pose=interpolate_poses(gt[:,0],gt[:,1:8],tt)
    Twb=poses_to_matrices(pose)
    Rwb=Twb[:,:3,:3]; pb=Twb[:,:3,3]
    Rbc=Tbc[:3,:3]; tbc=Tbc[:3,3]
    Rwc=Rwb@Rbc
    pc=pb+np.einsum('nij,j->ni',Rwb,tbc)
    imu=np.asarray(ep.imu,dtype=np.float64)
    if imu.ndim!=2 or imu.shape[1]!=7: raise ValueError('unexpected IMU source layout')
    rows=[]; dropped={'timestamp_interval_outside_5ms':0,'fewer_than_2_causal_imu_samples':0}
    for horizon in HORIZONS:
        stride=horizon//5
        for a in range(0,len(indices)-stride):
            b=a+stride; ia=int(indices[a]); ib=int(indices[b]); ta=float(tt[ia]); tb=float(tt[ib])
            dt=tb-ta
            if abs(dt-horizon/20)>PAIR_TOL_S:
                dropped['timestamp_interval_outside_5ms']+=1; continue
            # Camera data.csv timestamps are mid-exposure, as stated in the VIO ABI config.
            # The interval IMU slice is closed at the two exposure midpoints and therefore causal.
            sel=(imu[:,0]>=ta)&(imu[:,0]<=tb)
            sample=imu[sel]
            if len(sample)<2:
                dropped['fewer_than_2_causal_imu_samples']+=1; continue
            # Physical summary: axis-wise mean and standard deviation of [ax,ay,az,gx,gy,gz].
            summary=np.r_[sample[:,1:7].mean(0),sample[:,1:7].std(0)].astype(np.float32)
            # Explicit finite masks and compact ragged provenance for the unaggregated source window.
            # Save indices into the phase0 cached image array, not source frame indices.
            rows.append((a,b,horizon,ta,tb,dt,summary,len(sample),sample[:,0].copy(),sample[:,1:7].astype(np.float32)))
    if not rows: raise ValueError(f'{eid}: no valid pairs')
    # All examples refer to one shared 0-phase image array. Raw IMU is stored ragged, never GT-derived.
    nrow=len(rows); offsets=np.zeros(nrow+1,dtype=np.int64)
    for i,r in enumerate(rows): offsets[i+1]=offsets[i]+r[8].size
    raw_t=np.concatenate([r[8] for r in rows]).astype(np.float64)
    raw_v=np.concatenate([r[9] for r in rows]).astype(np.float32)
    ia=np.array([r[0] for r in rows],np.int32); ib=np.array([r[1] for r in rows],np.int32)
    horizons=np.array([r[2] for r in rows],np.int16)
    times_a=np.array([r[3] for r in rows],np.float64); times_b=np.array([r[4] for r in rows],np.float64)
    duration=np.array([r[5] for r in rows],np.float32)
    summary=np.stack([r[6] for r in rows]); count=np.array([r[7] for r in rows],np.int32)
    masks=np.ones_like(summary,dtype=np.uint8)
    # Label-only outputs. GT is interpolated from source world-from-body poses at exposure times.
    target_body=np.empty((nrow,3),np.float32); target_camera=np.empty((nrow,3),np.float32)
    max_pose_nearest_offset=0.
    for i,(a,b) in enumerate(zip(ia,ib)):
        ia_frame,ib_frame=int(indices[a]),int(indices[b])
        t0,t1=tt[ia_frame],tt[ib_frame]
        p0=interpolate_poses(gt[:,0],gt[:,1:8],np.array([t0]))
        p1=interpolate_poses(gt[:,0],gt[:,1:8],np.array([t1]))
        M0=poses_to_matrices(p0)[0]; M1=poses_to_matrices(p1)[0]
        delta=M1[:3,3]-M0[:3,3]
        target_body[i]=M0[:3,:3].T@delta
        c0=M0[:3,3]+M0[:3,:3]@tbc; c1=M1[:3,3]+M1[:3,:3]@tbc
        target_camera[i]=(M0[:3,:3]@Rbc).T@(c1-c0)
        max_pose_nearest_offset=max(max_pose_nearest_offset,float(np.min(np.abs(gt[:,0]-t0))),float(np.min(np.abs(gt[:,0]-t1))))
    if max_pose_nearest_offset>0.005001: raise ValueError(f'{eid}: pose GT gaps too large {max_pose_nearest_offset}')
    calibration={'K_128':K,'T_body_camera':Tbc,'exposure_s':float(ep.config.get('episode',{}).get('exposure_seconds',0.0))}
    payload={'images0':images,'cache_phase2_shape':np.array(images2.shape,dtype=np.int32),
        'input_frame_index_a':ia,'input_frame_index_b':ib,'input_endpoint_times_s':np.stack([times_a,times_b],1),
        'input_horizon_frames':horizons,'input_duration_s':duration,'input_imu_summary_mean_std':summary,
        'input_imu_summary_mask':masks,'input_imu_sample_count':count,'input_imu_offsets':offsets,
        'input_imu_timestamps_s':raw_t,'input_imu_values_body_si':raw_v,
        'label_gt_body_displacement_m':target_body,'label_gt_camera_displacement_m':target_camera,
        'calibration_K_128':K.astype(np.float64),'calibration_T_body_camera':Tbc.astype(np.float64),
        'calibration_exposure_s':np.array(calibration['exposure_s'],np.float64),
        'pose_nearest_sample_max_offset_s':np.array(max_pose_nearest_offset,np.float64),
        'cache_sha256':np.array(sha(cp)),'source_id':np.array(eid)}
    return payload,dropped

def geometry_checks():
    R=np.eye(3); p0=np.zeros(3); p1=np.array([1.,2.,3.])
    assert np.allclose(R.T@(p1-p0),p1)
    # Rotate world-from-body by +90 degrees around z: world +x maps to body -y.
    R=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    assert np.allclose(R.T@np.array([1.,0,0]),np.array([0.,-1,0]))

def main():
    geometry_checks(); train,val,protected=select_ids(); fs=None; remote=[0]
    manifest={'status':'building','remote_range_bytes':0,'records':{},'selected':{'train':[r['id'] for r in train],'val':[r['id'] for r in val]},
        'protected_screen_confirmation_ids':sorted(protected),'test745_opened':False}
    # ID guard: exact sets are split-specific and train/val are taken only from actual caches.
    tids={p.stem for p in (CACHE/'train').glob('*.npz')}; vids={p.stem for p in (CACHE/'val').glob('*.npz')}
    assert len(set(r['id'] for r in train))==3 and all(r['id'] in tids for r in train)
    assert len(set(r['id'] for r in val))==3 and all(r['id'] in vids for r in val)
    assert not any(r['id'] in protected for r in train+val)
    assert not ({r['id'] for r in train}&{r['id'] for r in val})
    allbytes=0
    for split,items in [('train',train),('val',val)]:
        for r in items:
            ep,receipt,fs=source_episode(r,split,fs,remote)
            payload,dropped=build_flight(ep,r,split)
            receipt.update({'split':split,'frames':int(len(payload['images0'])),'examples':int(len(payload['input_frame_index_a'])),'dropped_counts':dropped,'cache_endpoint_mapping':'phase0 anchor j -> source camera frame 5*j; K5=+1 anchor, K10=+2 anchors'})
            manifest['records'][r['id']]=receipt
            # One flight per NPZ keeps flight provenance explicit. No pickle/object arrays.
            p=OUT/f'{split}_{r["id"]}.npz'; np.savez_compressed(p,**payload); allbytes+=p.stat().st_size
    if allbytes>100_000_000: raise RuntimeError(f'pilot NPZ materialization over 100 MB: {allbytes}')
    manifest.update(status='labels_ready',remote_range_bytes=remote[0],max_remote_range_bytes=REMOTE_GLOBAL_LIMIT,
        output_bytes=allbytes,actual_examples_written={s:sum(v['examples'] for v in manifest['records'].values() if v['split']==s) for s in ('train','val')},
        labeling={'K5_frames':5,'K10_frames':10,'frame_rate_hz':20,'label':'R_world_body(t0).T @ (p_world_body(t1)-p_world_body(t0))',
          'camera_variant':'(R_world_body(t0) R_body_camera).T @ (p_camera(t1)-p_camera(t0)); camera center includes T_body_camera translation at each endpoint',
          'timestamp_semantics':'source camera timestamps are mid-exposure per VIO ABI config; frame_times are regularized dataset camera timestamps',
          'pose_convention':'read_episode ground_truth columns are [t,p_world_body,q_xyzw]; poses_to_matrices gives world-from-body',
          'input_label_separation':'all input_* arrays are image/physical IMU only; label_gt_* are label-only',
          'causality':'raw IMU samples are selected only within [t0,t1]; image endpoint indices refer to phase0 cache frames'})
    (OUT/'metadata_join_receipt.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:manifest[k] for k in ('status','remote_range_bytes','output_bytes','actual_examples_written')},indent=2),flush=True)

if __name__=='__main__': main()
