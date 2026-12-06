import sys,json,glob,statistics as s,numpy as np
E='/data/backups/rganapa/Sebastian/gen3/evals/'
M={r['id']:r['environment'] for r in json.load(open('/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/val90_manifest.json'))['val']}
def load(n,pool='val90'):
    R={r['id']:r for r in json.load(open(E+f'un_{n}__{pool}.json')) if r.get('ate') is not None}
    fs=[np.load(f).ravel() for f in glob.glob(E+f'un_{n}/{pool}/*/*/*/report/logs/*/fuel.npy')+glob.glob(E+f'un_{n}/{pool}/*/*/report/logs/*/fuel.npy')]
    pk=max(f.max() for f in fs)/1e6 if fs else float('nan')
    return R,pk,(np.concatenate(fs).mean()/1e6 if fs else float('nan'))
if __name__=='__main__':
    pool=sys.argv[1]
    for n in sys.argv[2:]:
        R,pk,mf=load(n,pool);a=[r['ate'] for r in R.values()]
        env={}
        for i,r in R.items(): env.setdefault(M.get(i,'?'),[]).append(r['ate'])
        print(f"{n:12s} n{len(a)} mean {s.mean(a):.4f} med {s.median(a):.4f} peak {pk:.3f}M meanfuel {mf:.2f}M | "+' '.join(f"{k[:2]} {s.mean(v):.3f}/{s.median(v):.3f}" for k,v in sorted(env.items())))
