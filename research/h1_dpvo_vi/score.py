import sys,glob,json,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from lib import *
GE='/data/backups/rganapa/Sebastian/gen3/evals/'
def sc(name):
    d={};div=0
    for f in ALL:
        a=[]
        for r in range(3):
            p=glob.glob(GE+f'h1_{name}_r{r}/pool61/*/{f}/report/logs/*/estimate.tum')
            if not p: break
            x=ate(np.loadtxt(p[0])[:,1:4],gt(f)); a.append(x); div+=int((not np.isfinite(x)) or x>2)
        if len(a)==3: d[f]=np.mean(a)
    return d,div
def summ(d):
    R=np.mean([d[f] for f in FL['room']]); w=np.mean([d[f] for f in FL['w13']]); r=np.mean([d[f] for f in FL['rest26']]); Fo=np.mean([d[f] for f in FL['w13']+FL['rest26']])
    return R,w,r,Fo,0.5*R+0.5*Fo
if __name__=='__main__':
    base,_=sc('null'); b=summ(base)
    for n in sys.argv[1:]:
        d,div=sc(n)
        if len(d)<61: print(n,'incomplete',len(d)); continue
        s=summ(d); print(f'{n:12s} Rooms {s[0]:.3f} ({100*(s[0]/b[0]-1):+.0f}%) w13 {s[1]:.3f} ({100*(s[1]/b[1]-1):+.0f}%) rest26 {s[2]:.3f} ({100*(s[2]/b[2]-1):+.0f}%) Forest39 {s[3]:.3f} weighted {s[4]:.3f} (sf80 {b[4]:.3f}) div>2m {div}/183')
