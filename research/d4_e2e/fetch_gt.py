# resumable: download each train1000 raw zip (HF viobench-stage3 TRAIN split), save GT poses at anchors (phases 0,2) -> gt/<id>.npz, delete zip
import os,sys,json,csv,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.environ['HF_HOME']=os.environ['HF_DATASETS_CACHE']='/data/backups/rganapa/Sebastian/tmp/hf'
D=Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/d4_e2e'); RAW=Path('/data/backups/rganapa/Sebastian/tmp/d4_raw'); REPO='SentientNapkin/viobench-stage3'
ids=[l.strip() for l in open(D/'train1000_ids.txt') if l.strip()]
META={}
for l in open('/data/backups/rganapa/Sebastian/gen3/agents/net/cache/train_meta.jsonl'):
    r=json.loads(l); META[r['id']]=r
def one(n):
    out=D/'gt'/(n+'.npz')
    if out.exists(): return n,'cached'
    try:
        from huggingface_hub import hf_hub_download
        from viobench.tools.datasets.storage import read_episode
        from viobench.tools.geometry import poses_to_matrices, interpolate_poses
        z=Path(hf_hub_download(REPO,META[n]['path'],repo_type='dataset',local_dir=str(RAW)))
        ep=read_episode(z,frames='lazy'); gt=ep.ground_truth; t=ep.frame_times; d={}
        for p in (0,2):
            a=np.arange(p,ep.num_frames,5); d[f'T{p}']=poses_to_matrices(interpolate_poses(gt[:,0],gt[:,1:8],t[a]))
        np.savez(str(out)+'.tmp.npz',**d); os.replace(str(out)+'.tmp.npz',out); z.unlink(); return n,'ok'
    except Exception as e:
        for p in RAW.rglob(n+'.zip*'): p.unlink()
        return n,'ERR %r'%e
if __name__=='__main__':
    RAW.mkdir(exist_ok=True)
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 8) as p:
        for i,(n,s) in enumerate(p.map(one,ids)):
            if i%20==0 or s.startswith('ERR'): print(i,n,s,flush=True)
