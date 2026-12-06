"""paired.py A1,A2,A3 -- B1,B2,B3 : per-flight mean over replicates, paired bootstrap (flights) of mean ATE ratio B/A. names: pd1b_* or fa_* (gen3/evals/<name>__val90.json)"""
import sys, json, random, statistics as s
E='/data/backups/rganapa/Sebastian/gen3/evals/'
def load(names):
    D=[{r['id']:r['ate'] for r in json.load(open(E+n+'__val90.json')) if r.get('ate') is not None} for n in names]
    ks=set(D[0]).intersection(*[set(d) for d in D[1:]])
    return {k:sum(d[k] for d in D)/len(D) for k in ks}
sep=sys.argv.index('--'); A=load(sys.argv[1:sep]); B=load(sys.argv[sep+1:])
ks=sorted(set(A)&set(B)); a=[A[k] for k in ks]; b=[B[k] for k in ks]
random.seed(0); r=[]
for _ in range(5000):
    idx=[random.randrange(len(ks)) for _ in ks]; r.append(sum(b[i] for i in idx)/sum(a[i] for i in idx))
r.sort(); print(f'n={len(ks)} meanA {sum(a)/len(a):.4f} meanB {sum(b)/len(b):.4f} ratio {sum(b)/sum(a):.4f} 95% CI [{r[125]:.3f},{r[4875]:.3f}] better on {sum(1 for x,y in zip(a,b) if y<x)}/{len(ks)}')
