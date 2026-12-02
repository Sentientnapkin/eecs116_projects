import sys,json,numpy as np
G='/data/backups/rganapa/Sebastian/gen3/evals/'
def m(n):
    r=[{x['id']:x for x in json.load(open(G+f'po_{n}_r{i}__pool91.json'))} for i in range(3)]
    return {k:(np.mean([a[k]['ate'] for a in r]),max(a[k]['peak'] or 0 for a in r)) for k in r[0]}
base=m(sys.argv[1])
for n in sys.argv[1:]:
    d=m(n); s=n.ljust(8)
    for g,k in (('room','-ro-'),('wh','-wa-'),('forest','-fo-')):
        ks=[f for f in d if k in f]; a=np.mean([d[f][0] for f in ks]); b=np.mean([base[f][0] for f in ks]); s+=f' {g} {a:.3f} ({100*(a/b-1):+.1f}%)'
    s+=f' | all {np.mean([v[0] for v in d.values()]):.3f} peak {max(v[1] for v in d.values())/1e6:.2f}M'
    print(s)
