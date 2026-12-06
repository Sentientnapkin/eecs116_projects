"""score.py NAME [BASE=sf80] : pool61 3-rep means: Rooms/w13/rest26/Forest39, weighted=0.5R+0.5F; per-flight divergences (>2 m / NaN)."""
import sys,json,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from lib import FL
GE='/data/backups/rganapa/Sebastian/gen3/evals/'
def load(n):
    D={}
    for r in range(3):
        try: rows=json.load(open(GE+f'h5_{n}_r{r}__pool61.json'))
        except Exception: continue
        for x in rows: D.setdefault(x['id'],[]).append(np.nan if x['ate'] is None else x['ate'])
    return {k:np.mean(v) for k,v in D.items() if len(v)==3}
def summ(D):
    g={k:np.mean([D[f] for f in FL[k] if f in D]) for k in FL}; F=[D[f] for f in FL['w13']+FL['rest26'] if f in D]
    return g['room'],g['w13'],g['rest26'],np.mean(F),0.5*g['room']+0.5*np.mean(F)
if __name__=='__main__':
    n=sys.argv[1]; b=sys.argv[2] if len(sys.argv)>2 else 'sf80'
    A,B=load(n),load(b); c=sorted(set(A)&set(B)); A={k:A[k] for k in c}; B={k:B[k] for k in c}
    sa,sb=summ(A),summ(B)
    print(n,'n=%d'%len(c),'R %.4f w13 %.4f rest26 %.4f F39 %.4f W %.4f'%sa,'| base R %.4f w13 %.4f rest26 %.4f F39 %.4f W %.4f'%sb,'| d%% R %+.1f w13 %+.1f r26 %+.1f F %+.1f W %+.1f'%tuple(100*(x/y-1) for x,y in zip(sa,sb)),'| diverge',[k for k,v in A.items() if not v<2])
