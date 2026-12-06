import numpy as np, json, glob, os
R='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
C=R+'c0_ceiling/'; M=R+'m1_dpvo_micro/'
FL=json.load(open(C+'flights.json'))
ALL=FL['room']+FL['w13']+FL['rest26']
SCENE={f:s for s in FL for f in FL[s]}
def gt(f): return np.loadtxt(C+f'data/{f}/gt_rel.tum')[:,1:8]
def umeyama(src,dst):
    ms,md=src.mean(0),dst.mean(0); s=src-ms; d=dst-md
    U,D,Vt=np.linalg.svd(d.T@s/len(src)); S=np.eye(3)
    if np.linalg.det(U)*np.linalg.det(Vt)<0: S[2,2]=-1
    Rr=U@S@Vt; sc=(D*np.diag(S)).sum()/((s**2).sum()/len(src)); return sc,Rr,md-sc*Rr@ms
def ate(P,G): return float(np.sqrt(np.mean(np.sum((P-G[:,:3])**2,1))))
def sim3(P,G):
    sc,Rr,t=umeyama(P,G[:,:3]); return float(np.sqrt(np.mean(np.sum((sc*(Rr@P.T).T+t-G[:,:3])**2,1))))
def g38(f,rep):
    p=glob.glob(f'/data/backups/rganapa/Sebastian/gen3/evals/m1_g38_r{rep}/pool61/*/{f}/report/logs/*/estimate.tum')[0]
    return np.loadtxt(p)[:,1:8]
def group(f): return 'room' if f in FL['room'] else ('w13' if f in FL['w13'] else 'rest26')
def summarize(d,key=None):
    out={}
    for g in ('room','w13','rest26'):
        v=[d[f] for f in FL[g] if f in d]; out[g]=(float(np.mean(v)),float(np.median(v)),len(v)) if v else None
    return out
