"""Step0(a2): sf80 estimate attitude/position error vs GT body rate / velocity: visual t_d, R_ci tilt, gyro-scale signature."""
import sys,glob,json,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf/step0')
from lib import *
from ekf import q2R,Log,Exp
GE='/data/backups/rganapa/Sebastian/gen3/evals/'
TAG=sys.argv[1] if len(sys.argv)>1 else 'po_d80'
def est(f):
    d=glob.glob(GE+f'{TAG}/pool91/*/{f}/report/logs/*/')[0]; return np.loadtxt(d+'estimate.tum')[:,1:8]
rows=[]
for f in ALL:
    G=gt(f); E=est(f); N=min(len(G),len(E)); G,E=G[:N],E[:N]
    Rg=[q2R(G[k,3:7]) for k in range(N)]; Re=[q2R(E[k,3:7]) for k in range(N)]
    eb=np.array([Log(Rg[k].T@Re[k]) for k in range(N)])      # cam-frame attitude error
    w=np.zeros((N,3)); 
    for k in range(1,N-1): w[k]=Log(Rg[k-1].T@Rg[k+1])/0.1   # cam-frame rate
    v=np.zeros((N,3)); v[1:-1]=(G[2:,:3]-G[:-2,:3])/0.1
    ep=E[:,:3]-G[:,:3]
    rows.append((f,eb,w,v,ep,Rg,G[:,:3]))
sl=slice(40,-40)
def reg(X,Y):  # Y = X*s ; per component pooled scalar slope and 3x3 matrix
    A=np.vstack(X); B=np.vstack(Y); M,*_=np.linalg.lstsq(A,B,rcond=None); return M.T
def boot(fn,n=400,seed=0):
    rs=np.random.default_rng(seed); out=[]
    for _ in range(n):
        idx=rs.integers(0,len(rows),len(rows)); out.append(fn([rows[i] for i in idx]))
    out=np.array(out); return out.mean(0),out.std(0)
# (1) attitude error level vs body rate: eb = T w + c   -> T ~ t_d * I (+tilt-rate coupling); intercept = const tilt
def lvl(R):
    X=[];Y=[]
    for f,eb,w,v,ep,Rg,p in R:
        e=eb[sl]; ww=w[sl]; X.append(np.c_[ww,np.ones(len(ww))]); Y.append(e-np.mean(e,0)*0)   # intercept per pooled
    A=np.vstack(X); B=np.vstack(Y); M,*_=np.linalg.lstsq(A,B,rcond=None); return M.T[:, :3].ravel().tolist()+M.T[:,3].tolist()
m,s=boot(lvl); 
print('att err vs cam-frame rate: slope matrix (s) [t_d would be +-diag] and intercept (mrad)\n',np.round(m[:9].reshape(3,3)*1e3,2),'ms  boot sd\n',np.round(s[:9].reshape(3,3)*1e3,2),'\n intercept mrad',np.round(m[9:]*1e3,2),'sd',np.round(s[9:]*1e3,2))
# trace-based t_d estimate: mean of diag
print('t_d(att) ms = %.2f +- %.2f'%(np.mean(np.diag(m[:9].reshape(3,3)))*1e3, np.sqrt(np.sum(np.diag(s[:9].reshape(3,3))**2))/3*1e3))
# (2) world-frame position error vs world velocity: ep = v*td
def pos(R):
    X=np.concatenate([v[sl].ravel() for f,eb,w,v,ep,Rg,p in R]); Y=np.concatenate([ep[sl].ravel() for f,eb,w,v,ep,Rg,p in R]); return [float(X@Y/(X@X))]
m2,s2=boot(pos); print('pos err = v*td  td ms %.1f +- %.1f (confounded with drift)'%(m2[0]*1e3,s2[0]*1e3))
# (3) gyro-scale signature: 1-s attitude error increment (cam frame) vs integrated rate over the same second
def gsc(R):
    X=[];Y=[]
    for f,eb,w,v,ep,Rg,p in R:
        N=len(eb)
        for k in range(20,N-20,10):
            # increment of world error rotvec, rotated to cam frame k
            Rk=Rg[k]; a=Rg[k-20]; 
            ew0=Rg[k-20]@eb[k-20]; ew1=Rk@eb[k]; d=Rk.T@(ew1-ew0)
            om=Log(a.T@Rk); X.append(om); Y.append(d)
    X=np.array(X);Y=np.array(Y); M,*_=np.linalg.lstsq(X,Y,rcond=None); return M.T.ravel().tolist()
m3,s3=boot(gsc,200); print('1-s attitude error increment vs 1-s rotation: matrix (x1e3; gyro scale/misalignment signature; filter-corrected)\n',np.round(m3.reshape(3,3)*1e3,1),'\n sd',np.round(s3.reshape(3,3)*1e3,1))
