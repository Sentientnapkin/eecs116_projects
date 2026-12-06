"""build per-window table: python a1_tab.py -> tab_v0.npz  (windows of W frames, paired d1000 vs d100)"""
import sys,glob,os,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
from concurrent.futures import ThreadPoolExecutor as ProcessPoolExecutor
G='/data/backups/rganapa/Sebastian/gen3/'; R='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
W=40
def excl():
    s=set()
    for d in ['server_twin/pools/v2_72','server_twin/pools/server_twin_72','server_twin/pools/server_twin_24','server_twin/pools/server_twin_120','final_accum/pools/val90']:
        s|={os.path.basename(p)[:-4] for p in glob.glob(R+d+'/*.zip')}
    return s
def run(name,fid):
    d=glob.glob(G+f'evals/{name}/val749/*/{fid}/report/logs/*/')
    if not d: return None
    est=np.loadtxt(d[0]+'estimate.tum')
    st=[l.split()[1:] for l in open(d[0]+'stderr.txt') if l.startswith('F1 ')]
    return est,np.array(st,float)
def one(fid):
    a=run('f1d_d1000',fid); b=run('f1d_d100',fid)
    if a is None or b is None: return None
    ep=read_episode(G+f'pools/val749/{fid}.zip'); g=ep.ground_truth_state()[:,:3]; n=len(g)
    ea=a[0][:n,1:4]-g; eb=b[0][:n,1:4]-g
    if len(a[1])<n-1 or len(b[1])<n-1: return None
    rows=[]
    for t0 in range(60,n-W,W):  # skip startup (3 s)
        t1=t0+W; sl=slice(t0,t1)
        sp=np.linalg.norm(g[t1]-g[t0])
        r=[t0, np.linalg.norm(ea[t1]-ea[t0]), np.linalg.norm(eb[t1]-eb[t0]), (ea[sl]**2).sum(1).mean(), (eb[sl]**2).sum(1).mean(), sp]
        for s in (a[1],b[1]): r+=list(s[t0:t1].mean(0))   # 17 cols each: k n0 n1 n2 cov1000 cov300 cov100 q5 q50 q95 0 gE lines nfree free1000 freeweak gov
        rows.append(r)
    return fid,np.array(rows),np.sqrt((ea**2).sum(1).mean()),np.sqrt((eb**2).sum(1).mean())
if __name__=='__main__':
    ex=excl(); ids=sorted(os.path.basename(p)[:-4] for p in glob.glob(G+'pools/val749/*.zip')); ids=[i for i in ids if i not in ex]
    print(len(ids),'flights after exclusion')
    with ProcessPoolExecutor(20) as P: out=[o for o in P.map(one,ids) if o]
    fid=np.concatenate([[o[0]]*len(o[1]) for o in out]); X=np.concatenate([o[1] for o in out])
    np.savez('tab_v0.npz',fid=fid,X=X,ids=np.array([o[0] for o in out]),ate=np.array([[o[2],o[3]] for o in out]))
    print(X.shape)
