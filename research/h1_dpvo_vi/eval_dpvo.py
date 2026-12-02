"""eval_dpvo.py WINDIR [WINDIR2...] : DPVO's own causal orientation error (deg, full & yaw-about-gravity-free? full 3dof) at 30/60 s + scale-free Sim3 ATE, per group."""
import sys,json,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from lib import *
from ekf import q2R,Log,win_poses
def run(win):
    res={}
    for f in ALL:
        try: W=np.load(win+f+'.npy'); init=np.load(win+f+'.init.npy')
        except Exception: continue
        G=gt(f); N=len(W); P=np.full((N,3),np.nan); Rm=[None]*N
        for k in range(N):
            d=win_poses(W[k])
            if k in d: Rm[k]=d[k][0]; P[k]=d[k][1]
        v=[k for k in range(N) if Rm[k] is not None]
        if len(v)<50: res[f]=dict(fail=1); continue
        ang={}
        for s,k in ((30,600),(60,1199)):
            kk=max([j for j in v if j<=k]); d=q2R(G[kk,3:7]).T@Rm[kk]; ang[s]=np.degrees(np.linalg.norm(Log(d)))
        Pf=P.copy(); last=None
        for k in range(N):
            if np.isnan(Pf[k,0]): Pf[k]=last if last is not None else np.nan
            else: last=Pf[k]
        ok=~np.isnan(Pf[:,0]); s3=sim3(Pf[ok],G[ok]); res[f]=dict(fail=0,o30=ang[30],o60=ang[60],sim3=s3,init=int(np.argmax(init>0)),valid=len(v)/N)
    return res
if __name__=='__main__':
    for w in sys.argv[1:]:
        r=run(w.rstrip('/')+'/'); print(w)
        for g in ('room','w13','rest26'):
            x=[r[f] for f in FL[g] if f in r]; ok=[a for a in x if not a['fail']]
            if x: print(f"  {g:6s} n={len(x)} fail={len(x)-len(ok)} orient30={np.mean([a['o30'] for a in ok]):.2f} orient60={np.mean([a['o60'] for a in ok]):.2f} sim3={np.mean([a['sim3'] for a in ok]):.3f} (med {np.median([a['sim3'] for a in ok]):.3f}) init={np.median([a['init'] for a in ok]):.0f}")
        json.dump(r,open(w.rstrip('/')+'_eval.json','w'))
