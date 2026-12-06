import json,sys; sys.path.insert(0,'.')
from lib import *
D={}
for f in ALL:
    D[f]=[(np.load(M+f'traj/v0_{f}_{r}.npy'),g38(f,r)[:,:3]) for r in range(3)],gt(f)
def guard(pv,pg,w,tau):
    out=pg.copy(); ok=True
    for k in range(len(pv)):
        d=np.linalg.norm(pv[k]-pg[k])
        if not np.isfinite(d) or d>tau: ok=False
        if ok: out[k]=(1-w)*pv[k]+w*pg[k]
    return out
if __name__=='__main__':
  for w in (0,0.3,0.5):
    for tau in (1.5,2.5,4,1e9):
        row=[np.mean([np.mean([ate(guard(pv,pg,w,tau),D[f][1]) for pv,pg in D[f][0]]) for f in FL[gr]]) for gr in ('room','w13','rest26')]
        print('w',w,'tau',tau,' '.join(f'{x:.3f}' for x in row))
  print('g38 0.239 1.088 0.620')
