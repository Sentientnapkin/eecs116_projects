#!/usr/bin/env python3
import json,sys,re
from pathlib import Path
import numpy as np
p=Path(sys.argv[1]); log=p.read_text();
sys.path.insert(0, '/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import poses_to_matrices
flight=next(x.name for x in p.parents if x.name.startswith('s3v3va-')); ep=read_episode(Path('/data/backups/rganapa/Sebastian/gen3/out/keep')/(flight+'.zip'),frames='lazy'); truth=poses_to_matrices(ep.ground_truth_relative()); Rbc=ep.T_body_camera[:3,:3]; velocity=np.gradient(truth[:,:3,3],ep.frame_times,axis=0)
records=[json.loads(x) for x in re.findall(r'^SH_JSON (\{.*\})$',log,re.M)]; events=[list(map(float,x)) for x in re.findall(r'^SH_EVENT (\d+) (\d+) (\d+) ([^ ]+)$',log,re.M)]
print('records',len(records),'events',len(events))
rows=[]
priors={(r['stage'],r['frame']):r for r in records if r['arm']==0}
for r in records:
 d=r['D']; ci=r['clone_index']; col=24+6*ci
 A=np.array(r['R_anchor']).reshape(3,3); pred=np.array(r['prediction']); cross=np.array([[0,-pred[2],pred[1]],[pred[2],0,-pred[0]],[-pred[1],pred[0],0]])
 H=np.zeros((3,d)); H[:,6:9]=A.T; H[:,col+3:col+6]=-A.T; H[:,col:col+3]=cross
 P=np.array(priors[(r['stage'],r['frame'])]['P_before']).reshape(d,d); Q=np.array(r['P_after']).reshape(d,d) if 'P_after' in r else None; S=H@P@H.T+0.0064*np.eye(3); K=np.linalg.solve(S,H@P).T; res=np.array(r['measurement'])-pred
 pa=np.array(r['pos_after']); pb=np.array(r['pos_before']); aa=np.array(r['anchor_after']); ab=np.array(r['anchor_before']); Ra=np.array(r['R_anchor_after']).reshape(3,3); rel=Ra.T@(pa-aa); gt=np.array(r['gt']); expected=P-K@H@P
 frame=r['frame']; anchor=frame-5
 def truth_error(which):
  R0=np.array(r['R0_'+which]).reshape(3,3); M=R0@Rbc
  ptrue=M@truth[frame,:3,3]; atrue=M@truth[anchor,:3,3]; vtrue=M@velocity[frame]; rottrue=M@truth[frame,:3,:3]@Rbc.T
  rot=np.array(r['R_'+which]).reshape(3,3); angle=np.arccos(np.clip((np.trace(rottrue.T@rot)-1)/2,-1,1))
  return {'position':float(np.linalg.norm(np.array(r['pos_'+which])-ptrue)), 'anchor':float(np.linalg.norm(np.array(r['anchor_'+which])-atrue)), 'velocity':float(np.linalg.norm(np.array(r['vel_'+which])-vtrue)), 'attitude_rad':float(angle)}
 rows.append({'truth_before':truth_error('before'),'truth_after':truth_error('after'),'frame':r['frame'],'stage':r['stage'],'arm':r['arm'],'status':r['status'],'nis':float(res@np.linalg.solve(S,res)),'relative_error_before_m':float(np.linalg.norm(pred-gt)),'relative_error_after_m':float(np.linalg.norm(rel-gt)),'endpoint_correction_m':float(np.linalg.norm(pa-pb)),'anchor_correction_m':float(np.linalg.norm(aa-ab)),'position_gain_error_m':float(np.linalg.norm(pa-pb-(K@res)[6:9])),'posterior_covariance_max_error':float(np.max(np.abs(Q-(expected if r['status']==2 else P)))) if Q is not None else None,'prior_min_eigenvalue':float(np.linalg.eigvalsh((P+P.T)/2)[0]),'posterior_min_eigenvalue':float(np.linalg.eigvalsh((Q+Q.T)/2)[0]) if Q is not None else None,'posterior_asymmetry':float(np.max(np.abs(Q-Q.T))) if Q is not None else None,'hk':(H@K).tolist(),'gain_blocks':{'attitude':K[:3].tolist(),'velocity':K[3:6].tolist(),'position':K[6:9].tolist(),'gyro_bias':K[9:12].tolist(),'accel_bias':K[12:15].tolist(),'anchor_attitude':K[col:col+3].tolist(),'anchor_position':K[col+3:col+6].tolist(),'other_clones':np.delete(K[24:],np.s_[6*ci:6*ci+6],axis=0).tolist()},'predicted_relative_covariance':(H@P@H.T).tolist(),'correction':{'position':(pa-pb).tolist(),'anchor':(aa-ab).tolist(),'velocity':(np.array(r['vel_after'])-np.array(r['vel_before'])).tolist(),'gyro_bias':(np.array(r['bg_after'])-np.array(r['bg_before'])).tolist(),'accel_bias':(np.array(r['ba_after'])-np.array(r['ba_before'])).tolist()},'innovation':res.tolist(),'innovation_covariance':S.tolist()})
summary={}
for stage in (0,1):
 ev=[e for e in events if e[0]==stage]; summary[str(stage)]={'candidates':len(ev),'anchor_available':sum(e[2]==1 for e in ev),'arms':{}}
 for arm in range(6):
  v=[x for x in rows if x['stage']==stage and x['arm']==arm]; acc=[x for x in v if x['status']==2]
  if not v:continue
  summary[str(stage)]['arms'][str(arm)]={'samples':len(v),'accepted':len(acc),'relative_error_before_mean_m':float(np.mean([x['relative_error_before_m'] for x in acc])) if acc else None,'relative_error_after_mean_m':float(np.mean([x['relative_error_after_m'] for x in acc])) if acc else None,'mean_hk_diagonal':np.mean([np.diag(x['hk']) for x in v],axis=0).tolist(),'max_covariance_error':max((x['posterior_covariance_max_error'] for x in v if x['posterior_covariance_max_error'] is not None),default=None),'max_position_gain_error_m':max(x['position_gain_error_m'] for x in acc) if acc else None,'min_posterior_eigenvalue':min((x['posterior_min_eigenvalue'] for x in v if x['posterior_min_eigenvalue'] is not None),default=None),'max_posterior_asymmetry':max((x['posterior_asymmetry'] for x in v if x['posterior_asymmetry'] is not None),default=None)}
out={'log':str(p),'measurement_sigma_m':0.08,'oracle':'interpolated exposure pose for schedule logs, nearest pose label for pilot logs; rotation truth/estimated anchor mismatch is not corrected' ,'stages':summary,'rows':rows}; dst=Path(__file__).parent/(flight+'_analysis.json');dst.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(summary,indent=2));print(dst)
