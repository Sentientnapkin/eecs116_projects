import sys,json,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from lib import *
def ev(tag,rep,flights):
    out={}
    for f in flights:
        try: z=np.load(f'vi_{tag}/{f}_r{rep}.npz')
        except Exception: continue
        G=gt(f); e=ate(z['pos'],G); b=json.loads(str(z['boot'])); 
        P80=np.loadtxt(glob.glob(f'/data/backups/rganapa/Sebastian/gen3/evals/h1_null_r{rep}/pool61/*/{f}/report/logs/*/estimate.tum')[0])[:,1:4]
        out[f]=dict(ate=e,ate80=ate(P80,G),on=float(z['mode'].mean()),scale=b and b['scale'],ms=float(np.median(z['ms'])))
    return out
import glob
if __name__=='__main__':
    tag=sys.argv[1]; rep=int(sys.argv[2]) if len(sys.argv)>2 else 0
    r=ev(tag,rep,ALL)
    for f,v in r.items(): print(f[-14:],group(f),' '.join(f'{k}={x:.3f}' if isinstance(x,float) else f'{k}={x}' for k,x in v.items()))
    for g in ('room','w13','rest26'):
        x=[v for f,v in r.items() if group(f)==g]
        if x: print(g,len(x),'vi',np.mean([a['ate'] for a in x]),'sf80',np.mean([a['ate80'] for a in x]))
