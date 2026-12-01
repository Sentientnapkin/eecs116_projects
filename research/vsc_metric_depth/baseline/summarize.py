import json,hashlib,re,sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[3]; D=Path(__file__).resolve().parent; sys.path.insert(0,str(R))
from research.guard_fusion import traj as T
P=D/'runs'; names=['control','instrumented','packaged']; folders={n:next(P.glob(n+'-*')) for n in names}; scores={n:{r['episode']:r for r in json.loads((p/'scores.json').read_text())['rows']} for n,p in folders.items()}; ids=sorted(scores['control']); out={'cohort':'24-flight prior depth_validation proxy, not journal 12/6/6 manifest','episodes':{},'counters':'TRID cumulative at last observed 200-frame boundary: attempts, weak geometry, solve failures, behind camera, depth range, accepted'}
for e in ids:
 row={n:scores[n][e].get('ate_full') for n in names}; paths={n:next((folders[n]/e/'report/logs').glob('*/estimate.tum'),None) for n in names}; row['trajectory_sha256']={n:hashlib.sha256(p.read_bytes()).hexdigest() if p else None for n,p in paths.items()}
 try:
  t,truth,_=T.load_truth(D/'pool',e); g=T.load_guest(P,folders['control'].name,e,t); dt=t-t[0]; err=np.linalg.norm(g['states'][:,:3]-truth[:,:3],axis=1); row['position_rmse_first_5s_m']=float(np.sqrt(np.mean(err[dt<=5]**2)))
 except Exception as x: row['startup_error']=str(x)
 log=next((folders['instrumented']/e/'report/logs').glob('*/stderr.txt'),None); lines=[x for x in log.read_text(errors='replace').splitlines() if x.startswith('TRID ')] if log else []; row['last_cumulative_triangulation']=lines[-1] if lines else None
 out['episodes'][e]=row
for n in names:
 vals=[x[n] for x in out['episodes'].values() if x[n] is not None]; out[n+'_mean_ate_m']=float(np.mean(vals)) if vals else None; out[n+'_completed']=len(vals)
out['instrumented_control_trajectory_equal']=sum(x['trajectory_sha256']['instrumented']==x['trajectory_sha256']['control'] and x['trajectory_sha256']['control'] is not None for x in out['episodes'].values()); out['packaged_control_trajectory_equal']=sum(x['trajectory_sha256']['packaged']==x['trajectory_sha256']['control'] and x['trajectory_sha256']['control'] is not None for x in out['episodes'].values()); (D/'summary.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps({k:v for k,v in out.items() if k!='episodes'},indent=2))
