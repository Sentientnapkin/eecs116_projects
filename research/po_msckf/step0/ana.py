"""STEP0 analysis: yaw-leak forensic. usage: ana.py  -> step0/s0_rows.json, step0/s0_ts.npz"""
import sys,glob,json,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro'); sys.path.insert(0,'/dev/shm/sebastian-vio/viobench'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1')
from lib import *
from ekf import q2R,Log,Exp,win_poses,load
import gen_tab
P0='/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf/'
GE='/data/backups/rganapa/Sebastian/gen3/evals/'
FLS=FL['w13']+FL['room']
def grav(f):
    I=np.loadtxt(C+f'data/{f}/imu.csv',delimiter=',')[:20,4:7]; Rbc=np.array(json.load(open(C+f'data/{f}/meta.json'))['T_body_cam'])[:3,:3]
    g=(I.mean(0))@Rbc; return g/np.linalg.norm(g)
def run(f,tag='po_s0dump'):
    d=glob.glob(GE+f'{tag}/pool35/*/{f}/report/logs/*/')[0]
    E=np.loadtxt(d+'estimate.tum')[:,1:8]
    Y=np.array([l.split()[1:] for l in open(d+'stderr.txt') if l.startswith('Y ')],float)
    return E,Y
def yawerr(Rs,Rg,up): return np.array([up@Log(Rs[k]@Rg[k].T) for k in range(len(Rs))])   # world (cam0) error rotvec . up
def one(f):
    E,Y=run(f); G=gt(f); N=min(len(E),len(G)); E,G=E[:N],G[:N]
    m=json.load(open(C+f'data/{f}/meta.json')); Rbc=np.array(m['T_body_cam'])[:3,:3]; up=grav(f)
    S=load(f); t=S['t']; Ts=np.loadtxt(C+f'data/{f}/gt_rel.tum')[:N,0]
    Rg=[q2R(G[k,3:7]) for k in range(N)]; Re=[q2R(E[k,3:7]) for k in range(N)]
    ey=yawerr(Re,Rg,up); ew=np.array([Log(Re[k]@Rg[k].T) for k in range(N)])
    # DPVO latest pose of frame k (causal, as logged at time k)
    ed=np.full(N,np.nan); W=S['W']
    for k in range(N):
        Pp=win_poses(W[k]) if k<len(W) else {}
        if k in Pp: ed[k]=up@Log(Pp[k][0]@Rg[k].T)
    # truth bias (body frame) at frame times
    meta,D=gen_tab.one(glob.glob(P0+'pool35/'+f+'.zip')[0]); bgt=D[:N,10:13].astype(float)
    bgraw=bgt.copy(); tt=np.arange(N)/N; bgp=np.stack([np.polyval(np.polyfit(tt,bgraw[:,i],3),tt) for i in range(3)],1)   # smooth cubic truth bias (no noise-realisation tracking)
    kk=int(5/0.05); cs=np.cumsum(np.vstack([np.zeros(3),bgt]),0); lo=np.clip(np.arange(N)-kk,0,N); hi=np.clip(np.arange(N)+kk+1,0,N); bgt=(cs[hi]-cs[lo])/(hi-lo)[:,None]   # +-5 s smoothing of the +-1 s LS bias (noise floor ~1 mrad/s)
    I=np.loadtxt(C+f'data/{f}/imu.csv',delimiter=',')
    ti=I[:,0]*1e-9; wb=I[:,1:4]
    fr=Y[:,0].astype(int); bgE=np.full((N,3),np.nan); bgE[fr[fr<N]]=Y[fr<N,1:4]
    bgE=np.array([np.nan_to_num(bgE[i],nan=0) if False else bgE[i] for i in range(N)]); 
    # forward-fill
    for k in range(1,N):
        if np.isnan(bgE[k,0]): bgE[k]=bgE[k-1]
    if np.isnan(bgE[0,0]): bgE[0]=bgE[np.nanargmax(~np.isnan(bgE[:,0]))]
    jj=np.searchsorted(ti,Ts)   # first sample index with ti>=Ts[k]
    dts=np.diff(ti,append=ti[-1]+0.005)
    def integ(bfun):
        Rk=Rg[0].copy(); out=[0.0]
        for k in range(1,N):
            for j in range(jj[k-1],jj[k]): Rk=Rk@Exp(((wb[j]-bfun(k))@Rbc)*dts[j])
            out.append(up@Log(Rk@Rg[k].T))
        return np.array(out)
    # note: Rk is cam-in-world; yaw err in world = up . Log(Rk Rg^T)
    g_bg0=integ(lambda k:bgt[0]); g_bgt=integ(lambda k:bgt[k]); g_bge=integ(lambda k:bgE[k]); g_bge0=integ(lambda k:bgE[0]); g_bgp=integ(lambda k:bgp[k])
    # update components: Y cols: 0 fr,1-3 bg,4 sig_bgz,5-7 sig th,8: n1,9-11 dth1,12-14 dbg1,15 n2,16-18 dth2,19-21 dbg2
    upv=Rbc.T            # IMU-0 axes -> cam0 axes
    def up_yaw(c0):
        o=np.zeros(N); 
        for r in Y:
            k=int(r[0]); 
            if k<N: o[k]=up@(upv@r[c0:c0+3])
        return o
    dyw1=up_yaw(9); dyw2=up_yaw(16)
    dbz=np.zeros((N,2)); 
    for r in Y:
        k=int(r[0])
        if k<N: dbz[k,0]=r[14]; dbz[k,1]=r[21]
    # bg true vs est: z-component along gravity (body axis): project onto up in body: use bg_body . (Rbc up)
    ub=Rbc@up
    return dict(f=f,N=N,T=Ts,ey=ey,ed=ed,g_bg0=g_bg0,g_bgt=g_bgt,g_bge=g_bge,g_bge0=g_bge0,g_bgp=g_bgp,bgp=bgp@ub,bgt=bgt@ub,bge=bgE@ub,sigbgz=np.interp(np.arange(N),fr,Y[:,4]),sigyaw=np.interp(np.arange(N),fr,Y[:,7]),dyw1=dyw1,dyw2=dyw2,dbz=dbz,ew=ew)
if __name__=='__main__':
    from multiprocessing import Pool
    res={}
    for f in FLS:
        try: res[f]=one(f)
        except Exception as e: print('FAIL',f,repr(e)[:200])
    np.save(P0+'step0/s0_res.npy',np.array([res],dtype=object),allow_pickle=True); print(len(res))
