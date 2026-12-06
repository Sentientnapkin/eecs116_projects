"""p0 forensics: per-flight e(t), kick/gradual classification, A/B bucket, kick event attribution.
usage: python analyze.py   (viobench venv; reads gen3/evals/p0_dump, selected.json) -> flights.json, kicks.json"""
import sys,json,os,glob,zipfile,tempfile,subprocess,shutil
import numpy as np
sys.path.insert(0,os.environ.get('VB','/dev/shm/sebastian-vio/viobench'))
from viobench.tools.datasets.storage import read_episode
from viobench.tools.runner.score import load_estimates
from viobench.tools.runner.metrics import evaluate_trajectory,fill_missing_states
H=os.path.dirname(os.path.abspath(__file__))
G='/data/backups/rganapa/Sebastian/gen3'
sel=json.load(open(H+'/selected.json'))
run=glob.glob(G+'/evals/p0_dump/pool/p0_dump-*/')[0]
def ate_of(d): return float(np.sqrt(np.mean(np.sum(d**2,1))))
def kicks(d,fr,W=1.0,K=3):
    """greedy: pick the K non-overlapping <=1 s windows whose removal (step d[b]-d[a] subtracted from frame b on, error otherwise
    kept) lowers ATE most; share = cumulative 1-ATE'/ATE."""
    n=len(d);t=fr;jb=np.searchsorted(t,t+W-0.025);a_idx=np.flatnonzero(jb<n);b_idx=jb[a_idx]
    a0=ate_of(d);d2=d.copy();used=np.zeros(n,bool);chosen=[];out=[]
    for _ in range(K):
        sq=np.sum(d2**2,1);cs=np.concatenate([[0],np.cumsum(d2,0).T.ravel()[:0]]) if False else None
        cumd=np.vstack([np.zeros(3),np.cumsum(d2,0)]);cumsq=np.concatenate([[0],np.cumsum(sq)])
        S=d2[b_idx]-d2[a_idx];tail=n-b_idx
        sumd=cumd[n]-cumd[b_idx]
        tot=cumsq[n]-cumsq[b_idx]-2*np.sum(S*sumd,1)+tail*np.sum(S**2,1)
        newsq=cumsq[b_idx]+tot  # sum over all frames after removal
        ok=np.array([not used[a:b+1].any() for a,b in zip(a_idx,b_idx)])
        newsq=np.where(ok,newsq,np.inf);o=int(np.argmin(newsq))
        if not np.isfinite(newsq[o]) or newsq[o]>=cumsq[n]: break
        a,b=int(a_idx[o]),int(b_idx[o]);step=d2[b]-d2[a];used[a:b+1]=True
        d2[b:]-=step;chosen.append((a,b,float(np.linalg.norm(step))));out.append(1-ate_of(d2)/a0)
    while len(out)<K: out.append(out[-1] if out else 0.0);chosen.append(chosen[-1] if chosen else (0,0,0.0))
    return chosen,out
res={}
tmp=tempfile.mkdtemp(dir='/tmp')
for fid,m in sel.items():
    try:
        z=zipfile.ZipFile(f'{G}/pools/val749/{fid}.zip')
        for n in z.namelist():
            if not n.endswith('.png'): z.extract(n,tmp)
        ep=read_episode(f'{tmp}/{fid}',frames='none');ft=np.asarray(ep.frame_times)
        gt=ep.ground_truth_state();rd=f'{run}/{fid}/report/logs/'+os.listdir(f'{run}/{fid}/report/logs')[0]
        est=fill_missing_states(load_estimates(rd+'/estimate.tum',ft))
        met=evaluate_trajectory(gt,est,ft)
        d=est[:,:3]-gt[:,:3];e=np.linalg.norm(d,axis=1)
        ch,sh=kicks(d,ft)
        # logs
        Z=[];S=[]
        for l in open(rd+'/stderr.txt'):
            if l.startswith('Z '):Z.append([float(x) for x in l.split()[1:]])
            elif l.startswith('S '):S.append([float(x) for x in l.split()[1:]])
        Z=np.array(Z);S=np.array(S)
        # yaw error (rad) via rotation angle of delta
        from viobench.tools.geometry import poses_to_matrices,invert,rotation_angles
        Tg=poses_to_matrices(gt);Te=poses_to_matrices(est);rot=rotation_angles((invert(Tg)@Te)[:,:3,:3])
        np.savez_compressed(f'{H}/traj/{fid}.npz',ft=ft,d=d,e=e,rot=rot,Z=Z,S=S,gtv=gt[:,7:10]) if os.path.isdir(H+'/traj') else None
        res[fid]=dict(group=m['group'],cls=m['setting_class'],regime=m['regime'],start=m['start'],ate=met.ate_rmse,sim3=met.sim3_ate_rmse,rpe=met.rpe_translation_rmse,
            scale=met.sim3_scale,dist=met.distance_travelled,drift=met.final_drift,dpm=met.drift_per_metre,rotrmse=float(np.degrees(met.rotation_rmse)),
            kicks=[dict(a=a,b=b,t0=float(ft[a]),jump=j,share=s) for (a,b,j),s in zip(ch,sh)],share1=sh[0],share3=sh[-1],nZ=len(Z),
            ate_ref=m['ate'])
        print(fid,round(met.ate_rmse,3),round(sh[-1],2),flush=True)
    except Exception as ex:
        print(fid,'ERR',repr(ex),flush=True)
    shutil.rmtree(f'{tmp}/{fid}',ignore_errors=True)
json.dump(res,open(H+'/flights.json','w'),indent=1)
