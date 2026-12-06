import sys,glob,json,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from lib import *
GE='/data/backups/rganapa/Sebastian/gen3/evals/'
base=json.load(open(M+'g38_scores.json'))['ate']
def sc(name):
    d={}
    for f in ALL:
        a=[]
        for r in range(3):
            p=glob.glob(GE+f'po_{name}_r{r}/pool61/*/{f}/report/logs/*/estimate.tum')
            if not p: break
            a.append(ate(np.loadtxt(p[0])[:,1:4],gt(f)))
        if len(a)==3: d[f]=np.mean(a)
    return d
for n in sys.argv[1:]:
    d=sc(n)
    if len(d)<61: print(n,'incomplete',len(d)); continue
    s=n.ljust(14)
    for g in ('room','w13','rest26'):
        a=np.mean([d[f] for f in FL[g]]); b=np.mean([base[f] for f in FL[g]]); s+=f' {g} {a:.3f} ({100*(a/b-1):+.0f}%)'
    print(s)
