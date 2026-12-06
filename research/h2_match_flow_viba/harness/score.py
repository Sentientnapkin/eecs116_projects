import sys,glob,json,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from lib import *
def sf80(f,rep):
    p=glob.glob(f'/data/backups/rganapa/Sebastian/gen3/evals/h2_sf80_r{rep}/pool61/*/{f}/report/logs/*/estimate.tum')[0]
    return np.loadtxt(p)
def table(d):
    """d: flight->ate. returns dict Rooms/w13/rest26/weighted(0.5*Rooms+0.5*Forest39)/n_div"""
    g=lambda k:float(np.mean([d[f] for f in FL[k]]))
    R=g('room');fo=float(np.mean([d[f] for f in FL['w13']+FL['rest26']]))
    return dict(Rooms=R,w13=g('w13'),rest26=g('rest26'),Forest=fo,weighted=.5*R+.5*fo,div=[f for f in ALL if not np.isfinite(d[f]) or d[f]>2])
if __name__=='__main__':
    out={}
    for rep in range(3):
        d={f:ate(sf80(f,rep)[:,1:4],gt(f)) for f in ALL}
        out[rep]=d;print(rep,{k:(round(v,4) if not isinstance(v,list) else len(v)) for k,v in table(d).items()})
    m={f:float(np.mean([out[r][f] for r in range(3)])) for f in ALL}
    json.dump(m,open('/data/backups/rganapa/Sebastian/eecs116_projects/research/h2_match_flow_viba/sf80/ate_mean3.json','w'))
    print('mean3',table(m))
