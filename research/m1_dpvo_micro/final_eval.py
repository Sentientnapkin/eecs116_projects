import sys,json; sys.path.insert(0,'.')
from tune import *
FIN=dict(DEF,L=2,abs=1,La=1,a_p0=0.1,a_p1=0.02,rob=1,gate=60,bgrw=0.002,barw=0.003,save=M+'traj/v0_')
res={}
for rep in range(3):
    r=evalprm(FIN,ALL,rep=rep,nw=16)
    for f,v in r.items(): res.setdefault(f,[]).append(v)
out={f:dict(ate=float(np.mean([x['ate'] for x in v])),sim3=float(np.mean([x['sim3'] for x in v])),ate_reps=[x['ate'] for x in v]) for f,v in res.items()}
json.dump(out,open(M+'v0_scores.json','w'))
g=json.load(open(M+'g38_scores.json')); tune=set(l.strip() for l in open(M+'tune_set.txt'))
def tab(sel,title):
    print(title)
    for gr in ('room','w13','rest26'):
        fs=[f for f in FL[gr] if f in out and sel(f)]
        if not fs: continue
        a=np.mean([out[f]['ate'] for f in fs]); b=np.mean([g['ate'][f] for f in fs]); a3=np.mean([out[f]['sim3'] for f in fs]); b3=np.mean([g['sim3'][f] for f in fs])
        print(f'  {gr:7s} n={len(fs):2d} v0 ATE {a:.3f} g38 {b:.3f} ({100*(a/b-1):+.0f}%) | Sim3 v0 {a3:.3f} g38 {b3:.3f} | median v0 {np.median([out[f]["ate"] for f in fs]):.2f} g38 {np.median([g["ate"][f] for f in fs]):.2f}')
tab(lambda f:True,'ALL'); tab(lambda f:f in tune,'tune-set'); tab(lambda f:f not in tune,'held-out')
