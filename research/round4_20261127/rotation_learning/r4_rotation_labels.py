#!/usr/bin/env python3
"""Bounded GT relative-rotation labels for the stage-3 compact image/IMU cache.

Remote train ZIPs are accessed by byte ranges through HfFileSystem; image PNG
members are never read. Only episode.json, cam0 calibration/timestamps, IMU CSV
(required by the official reader), and GT CSV are copied to a tiny temporary
ZIP. Whole remote ZIP downloads are forbidden by this script.
"""
import argparse, json, os, sys, zipfile, signal
from pathlib import Path

import numpy as np

ROOT = Path('/data/backups/rganapa/Sebastian')
GEN3 = ROOT / 'gen3'
CACHE = GEN3 / 'agents/net/cache'
KEEP = GEN3 / 'out/keep'
META = CACHE / 'train_meta.jsonl'
VIO = Path('/dev/shm/sebastian-vio/viobench')
sys.path.insert(0, str(VIO))
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import poses_to_matrices, interpolate_poses

REMOTE_PREFIX = 'datasets/SentientNapkin/viobench-stage3/'
REMOTE_BYTES_LIMIT = 1_000_000_000
PER_ARCHIVE_LIMIT = 7_000_000  # 128 worst-case archives remain under the global cap

class RangeFile:
    """Seekable ZIP reader whose only reads are explicit HTTP range reads."""
    def __init__(self, fs, path, size, cap, callback): self.fs, self.path, self.size, self.pos, self.nread, self.cap, self.callback = fs, path, size, 0, 0, cap, callback
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def tell(self): return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.size-self.pos
        n = min(n, self.size-self.pos)
        if n <= 0: return b''
        if self.nread+n > self.cap: raise RuntimeError(f'per-archive range cap {self.cap} exceeded')
        d = self.fs.cat_file(self.path, start=self.pos, end=self.pos+n)
        self.pos += len(d); self.nread += len(d); self.callback(len(d))
        return d
    def readable(self): return True
    def seekable(self): return True

def make_metadata_zip(zsrc, output):
    """Copy only reader metadata members; zsrc can be local path or RangeFile."""
    with zipfile.ZipFile(zsrc, 'r') as z:
        names = z.namelist()
        manifests = [n for n in names if n.endswith('/episode.json') and n.count('/') == 1]
        if len(manifests) != 1: raise ValueError(f'bad episode manifest count: {len(manifests)}')
        root = manifests[0].split('/')[0]
        wanted = [f'{root}/episode.json', f'{root}/mav0/cam0/sensor.yaml',
                  f'{root}/mav0/cam0/data.csv', f'{root}/mav0/imu0/data.csv',
                  f'{root}/mav0/state_groundtruth_estimate0/data.csv']
        # Assert that no image member is read. Guard unreasonable metadata expansion.
        sizes = [z.getinfo(n).file_size for n in wanted]
        if sum(sizes) > 8_000_000: raise ValueError(f'metadata payload too large: {sizes}')
        with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_STORED) as out:
            for n in wanted: out.writestr(n, z.read(n))
        return sum(sizes)

def rotation_labels(ep, phase=0):
    """GT relative camera SO(3) over adjacent 5-frame (.25 s) cache anchors."""
    t = np.asarray(ep.frame_times, dtype=np.float64)
    gt = np.asarray(ep.ground_truth, dtype=np.float64)
    # read_episode convention: [t, p_world_body, q_xyzw]; matrix is world-from-body.
    anchors = np.arange(phase, len(t), 5, dtype=np.int64)
    tt = t[anchors]
    pose = interpolate_poses(gt[:, 0], gt[:, 1:8], tt)
    T_world_body = poses_to_matrices(pose)
    R_world_body = T_world_body[:, :3, :3]
    R_body_camera = np.asarray(ep.T_body_camera)[:3, :3]
    R_world_camera = R_world_body @ R_body_camera
    # Pair k -> k+1: target maps camera(k+1) vectors into camera(k) coordinates.
    rel = np.einsum('nji,njk->nik', R_world_camera[:-1], R_world_camera[1:])
    return anchors[:-1], anchors[1:], rel.astype(np.float32)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--probe-train', action='store_true', help='read and verify only one remote train ZIP')
    p.add_argument('--count', type=int, default=128)
    p.add_argument('--phase', type=int, choices=(0,2), default=0)
    p.add_argument('--out', type=Path, default=Path('/data/backups/rganapa/Sebastian/tmp/r4_rotation_labels'))
    p.add_argument('--status-file', type=Path)
    return p.parse_args()

def main():
    a = parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(s) for s in META.open()]
    rows = [r for r in rows if r.get('split') == 'train' and r.get('quality') == 'ok' and
            r.get('roster_version') == '3' and r.get('id','').startswith('s3v3tr-') and
            (CACHE/'train'/f"{r['id']}.npz").is_file()]
    # Scene-spread pilot, round-robin class order, at most two episodes per scene.
    byclass={}
    for r in rows: byclass.setdefault(r.get('setting_class',''),[]).append(r)
    for cls in byclass: byclass[cls].sort(key=lambda r:(r.get('scene',''),int(r.get('seed') or 0)))
    chosen=[]; scene_count={}; class_count={}; cursor={k:0 for k in byclass}
    while len(chosen)<(1 if a.probe_train else a.count):
        moved=False
        for cls in sorted(byclass):
            arr=byclass[cls]
            while cursor[cls]<len(arr):
                r=arr[cursor[cls]];cursor[cls]+=1;scene=r.get('scene','')
                if scene and scene_count.get(scene,0)<2:
                    chosen.append(r);scene_count[scene]=scene_count.get(scene,0)+1
                    class_count[cls]=class_count.get(cls,0)+1;moved=True;break
        if not moved:break
    if not chosen: raise RuntimeError('no cached train flight rows available')
    meta={}
    fs=None
    if a.probe_train:
        from huggingface_hub import HfFileSystem
        fs=HfFileSystem()
    labels_dir=a.out/'train' if not a.probe_train else a.out/'probe'; labels_dir.mkdir(exist_ok=True)
    manifest_path=a.out/('probe_manifest.json' if a.probe_train else 'train_manifest.json')
    status_path=a.status_file or a.out/'status.json'
    old=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    meta=dict(old.get('records',{})); total_remote=int(old.get('remote_range_bytes',0))
    failed=[]
    status={'status':'running','pid':os.getpid(),'selected':len(chosen),'completed':len(meta),
            'remote_range_bytes':total_remote,'max_remote_range_bytes':REMOTE_BYTES_LIMIT,
            'per_archive_range_limit':PER_ARCHIVE_LIMIT,'training':'held_pending_local_relative_rotation_oracle_gate'}
    atomic_json(status_path,status)
    for i,r in enumerate(chosen):
        eid=r['id']; dst=labels_dir/(eid+'.npz')
        if dst.exists() and eid in meta: continue
        fd, tmpzip = None, None
        try:
            def timeout_handler(signum, frame): raise TimeoutError('per-item 180 s label timeout')
            signal.signal(signal.SIGALRM, timeout_handler); signal.alarm(180)
            if fs is None:
                from huggingface_hub import HfFileSystem
                fs=HfFileSystem()
            path=REMOTE_PREFIX+r['path']; info=fs.info(path)
            expected=r.get('sha256',''); lfs=getattr(info.get('lfs'), 'sha256', None)
            if expected and lfs and expected != lfs: raise RuntimeError(f'{eid}: HF LFS SHA mismatch {lfs} != {expected}')
            if int(info['size']) != int(r.get('bytes', info['size'])): raise RuntimeError(f'{eid}: size metadata mismatch')
            def record_bytes(n):
                nonlocal total_remote
                if total_remote+n > REMOTE_BYTES_LIMIT: raise RuntimeError('1 GB global remote-read cap exceeded')
                total_remote += n
                atomic_json(manifest_path, {'status':'running','selected':len(chosen),'class_counts':class_count,
                    'scene_count':len(scene_count),'remote_range_bytes':total_remote,'records':meta,'failed':failed})
            rf=RangeFile(fs,path,int(info['size']), min(PER_ARCHIVE_LIMIT, REMOTE_BYTES_LIMIT-total_remote), record_bytes)
            tmpzip=str(dst)+'.metadata.tmp.zip'
            metadata_bytes=make_metadata_zip(rf,tmpzip)
            if rf.nread > PER_ARCHIVE_LIMIT: raise RuntimeError(f'{eid}: range bytes {rf.nread} exceeds per-archive gate')
            ep=read_episode(tmpzip,frames='none')
            ia, ib, R=rotation_labels(ep,a.phase)
            np.savez_compressed(str(dst)+'.tmp.npz', anchor_a=ia, anchor_b=ib, R_gt=R,
                                times_a=np.asarray(ep.frame_times)[ia], times_b=np.asarray(ep.frame_times)[ib])
            os.replace(str(dst)+'.tmp.npz',dst)
            rec={'id':eid,'scene':r['scene'],'setting_class':r['setting_class'],'phase':a.phase,
                 'expected_sha256':expected,'hf_lfs_sha256':lfs,'archive_bytes':int(info['size']),
                 'range_bytes':rf.nread,'metadata_uncompressed_bytes':metadata_bytes,'pairs':len(R)}
            meta[eid]=rec
            print(json.dumps({'progress':i+1,'total':len(chosen),'id':eid,'range_bytes':rf.nread,'pairs':len(R)}),flush=True)
            status.update(status='running',completed=len(meta),remote_range_bytes=total_remote,last_id=eid,last_range_bytes=rf.nread)
            atomic_json(manifest_path, {'status':'running','selected':len(chosen),'class_counts':class_count,
               'scene_count':len(scene_count),'remote_range_bytes':total_remote,'records':meta,'failed':failed})
            atomic_json(status_path,status)
        except Exception as e:
            failed.append({'id':eid,'error':repr(e)})
            print(json.dumps({'progress':i+1,'total':len(chosen),'id':eid,'error':repr(e)}),flush=True)
            status.update(status='running_with_item_failures',failed=len(failed),last_id=eid,last_error=repr(e),remote_range_bytes=total_remote)
            atomic_json(manifest_path, {'status':'running_with_item_failures','selected':len(chosen),'class_counts':class_count,
               'scene_count':len(scene_count),'remote_range_bytes':total_remote,'records':meta,'failed':failed})
            atomic_json(status_path,status)
        finally:
            signal.alarm(0)
            if tmpzip and os.path.exists(tmpzip): os.unlink(tmpzip)
    if failed: raise RuntimeError(f'{len(failed)} labels failed; resumable manifest at {manifest_path}')
    atomic_json(manifest_path, {'status':'labels_ready','selected':len(chosen),'class_counts':class_count,
       'scene_count':len(scene_count),'remote_range_bytes':total_remote,'records':meta,'failed':failed})
    status.update(status='complete',completed=len(meta),remote_range_bytes=total_remote,failed=0,manifest=str(manifest_path))
    atomic_json(status_path,status)
    print(json.dumps({'status':'labels_ready','count':len(list(labels_dir.glob('*.npz'))), 'remote_range_bytes':total_remote,
       'probe_only':a.probe_train,'manifest':str(manifest_path)}),flush=True)

def atomic_json(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');os.replace(tmp,path)
if __name__=='__main__': main()
