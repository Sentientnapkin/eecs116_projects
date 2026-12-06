import sys,json,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/h2_match_flow_viba/harness')
from common import *; from vba import *; from fe_klt import KLT
fid,cfg,gtboot=sys.argv[1],json.loads(sys.argv[2]),int(sys.argv[3])
fl=Flight(fid);G=fl.gt[:,1:4]
if gtboot: fl.sf=(G,np.stack([quat2R(q) for q in fl.gt[:,4:8]]))
if cfg.pop('gtg',0):
    f2=Flight(fid);f2.sf=(G,np.stack([quat2R(q) for q in fl.gt[:,4:8]]));vv=VBA(f2,KLT(),dict(iters=0));vv.prev_frame={};vv.bootstrap(20);cfg['g_override']=vv.g.tolist();print('gGT',vv.g)
cfg['reset']=False;v=VBA(fl,KLT(),cfg);o=v.run();m=min(len(o),cfg.get('maxf',len(o)))
e=np.linalg.norm(o[:m,:3]-G[:m],axis=1);print(sys.argv[2],gtboot,'err30,40,50,end',np.round(e[[30,40,50,m-1]],3))
