"""Oracle ceiling of any startup fix on val749: replay ATE with the position error at frame N removed (offset) / frames<N zeroed.
usage: ceil.py  (viobench venv) -> ceil.json, prints weighted (0.5 R/.25 W/.25 F) mean ATE and gain for N in 40,90,150"""
import sys,os,glob,json,zipfile,tempfile,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
from viobench.tools.runner.score import load_estimates
from viobench.tools.runner.metrics import fill_missing_states
G='/data/backups/rganapa/Sebastian/gen3';run=glob.glob(G+'/evals/p2c_dump/val749/p2c_dump-*/')[0]
ate=lambda d:float(np.sqrt(np.mean(np.sum(d**2,1))))
tmp=tempfile.mkdtemp(dir='/tmp');out={}
for fid in sorted(os.listdir(run)):
    if not fid.startswith('s3v3va'):continue
    try:
        z=zipfile.ZipFile(f'{G}/pools/val749/{fid}.zip')
        for n in z.namelist():
            if not n.endswith('.png'): z.extract(n,tmp)
        ep=read_episode(f'{tmp}/{fid}',frames='none');ft=np.asarray(ep.frame_times);gt=ep.ground_truth_state()
        rd=f'{run}/{fid}/report/logs/'+os.listdir(f'{run}/{fid}/report/logs')[0]
        est=fill_missing_states(load_estimates(rd+'/estimate.tum',ft));d=est[:,:3]-gt[:,:3]
    except Exception as ex: print(fid,ex);continue
    r={'cls':fid.split('-')[1],'spd0':float(np.linalg.norm(gt[0,7:10])),'ate':ate(d)}
    for N in (40,90,150):
        d2=d.copy();d2[N:]-=d[N]-d[0];r[f'off{N}']=ate(d2)
        d2[:N]=0;r[f'zero{N}']=ate(d2)
    out[fid]=r
json.dump(out,open(os.path.dirname(os.path.abspath(__file__))+'/ceil.json','w'))
W={'ro':.5,'wa':.25,'fo':.25}
def wm(k,sel=lambda r:True):
    m={c:np.mean([r[k] for r in out.values() if r['cls']==c and sel(r)]) for c in W};return sum(W[c]*m[c] for c in W)
print('n',len(out))
for k in ['ate','off40','zero40','off90','zero90','off150','zero150']: print(k,'weighted %.4f plain %.4f'%(wm(k),np.mean([r[k] for r in out.values()])))
