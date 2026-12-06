"""sc.py POOL NAME... : mean ATE (R/F/W), peak fuel, mean fuel, score_live gain (peak*0.95, ATE*0.391/0.5334) for stage1b builds"""
import sys,json,glob,statistics as s,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum')
import score_live as SL
E='/data/backups/rganapa/Sebastian/gen3/evals/'
M={r['id']:r['environment'] for r in json.load(open('/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/val90_manifest.json'))['val']}
def load(n,pool='val90'):
    R={r['id']:r for r in json.load(open(E+f'pd1b_{n}__{pool}.json')) if r.get('ate') is not None}
    fs=[np.load(f).ravel() for f in glob.glob(E+f'pd1b_{n}/{pool}/*/*/report/logs/*/fuel.npy')]
    pk=max(f.max() for f in fs)/1e6 if fs else float('nan')
    return R,pk,(np.concatenate(fs).mean()/1e6 if fs else float('nan'))
def summ(n,pool='val90'):
    R,pk,mf=load(n,pool);a=[r['ate'] for r in R.values()]
    env={}
    for i,r in R.items(): env.setdefault(M.get(i,'?')[:2],[]).append(r['ate'])
    m=s.mean(a)
    return dict(n=len(a),ate=m,R=s.mean(env.get('ro',[np.nan])),F=s.mean(env.get('fo',[np.nan])),W=s.mean(env.get('wa',[np.nan])),peak=pk,meanfuel=mf,score=SL.gain(pk*0.95e6,m*0.391/0.5334))
if __name__=='__main__':
    for n in sys.argv[2:]:
        d=summ(n,sys.argv[1]);print(f"{n:14s} n{d['n']} ate {d['ate']:.4f} (R {d['R']:.3f} F {d['F']:.3f} W {d['W']:.3f}) peak {d['peak']:.3f} meanfuel {d['meanfuel']:.2f} score {d['score']:.2f}")
