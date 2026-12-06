import sys,json,glob,statistics as s,numpy as np
E='/data/backups/rganapa/Sebastian/gen3/evals/'
M={r['id']:r['environment'] for r in json.load(open('/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/val90_manifest.json'))['val']}
def load(pref,n,pool):
    R={r['id']:r['ate'] for r in json.load(open(E+f'{pref}_{n}__{pool}.json')) if r.get('ate') is not None}
    fs=[np.load(f).ravel() for f in glob.glob(E+f'{pref}_{n}/{pool}/**/fuel.npy',recursive=True)]
    return R,(max(f.max() for f in fs)/1e6 if fs else float('nan'))
pool=sys.argv[1]
refR,refpk=load('fa','ref',pool) if pool=='val90' else load('fa','ref',pool)
def line(n,R,pk):
    ids=[i for i in R if i in refR];a=np.array([R[i] for i in ids]);b=np.array([refR[i] for i in ids]);d=a-b
    env={}
    for i in ids: env.setdefault(M.get(i,'?')[:2],[]).append(R[i]-refR[i])
    return f"{n:6s} n{len(a)} mean {a.mean():.4f} med {np.median(a):.4f} p90 {np.percentile(a,90):.3f} d {d.mean():+.4f}±{d.std()/len(d)**.5:.4f} peak {pk:.3f}M | "+' '.join(f"{k} {np.mean(v):+.3f}" for k,v in sorted(env.items()))+f" | maxdiff {abs(d).max():.2e}"
print(line('ref',refR,refpk))
for n in sys.argv[2:]:
    try: R,pk=load('at',n,pool); print(line(n,R,pk))
    except Exception as e: print(n,'ERR',e)
