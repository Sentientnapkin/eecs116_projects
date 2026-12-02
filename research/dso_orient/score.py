"""score.py NAME... : unaligned ATE per group (Room/w13/rest26), 3-rep mean, from gen3/evals/do_NAME_r*__pool61.json"""
import sys,json,numpy as np
R='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
FL=json.load(open(R+'c0_ceiling/flights.json'))
def get(name):
    d={}
    for k in range(3):
        try: rows=json.load(open(f'/data/backups/rganapa/Sebastian/gen3/evals/do_{name}_r{k}__pool61.json'))
        except Exception: continue
        for r in rows: d.setdefault(r['id'],[]).append(r['ate'])
    return {f:np.mean([a for a in v if a is not None]) for f,v in d.items()}
if __name__=='__main__':
    base=get('ctl')
    for n in sys.argv[1:]:
        d=get(n); s=[]
        for g in ('room','w13','rest26'):
            v=[d[f] for f in FL[g] if f in d]; b=[base[f] for f in FL[g] if f in base and f in d]
            s.append(f'{g} {np.mean(v):.3f} ({100*(np.mean(v)/np.mean(b)-1):+.0f}%, n={len(v)}, better {sum(x<y for x,y in zip(v,b))})' if v else g+' -')
        print(n,' | '.join(s))
