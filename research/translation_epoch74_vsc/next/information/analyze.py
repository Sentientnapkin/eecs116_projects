#!/usr/bin/env python3
import json,hashlib,zipfile,io,glob
from pathlib import Path
import numpy as np
def rotation(q):
 q=q/np.linalg.norm(q,axis=1)[:,None];x,y,z,w=q.T
 return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=1).reshape(-1,3,3)
H=Path(__file__).resolve().parent; ROOT=H.parents[3]; E=ROOT/'research/translation_epoch74_vsc/evaluation'; D=ROOT/'research/stage2_translation_512_evaluation/artifacts/512/records'; BASE=H/'runs/production-3f6ba021'; rows=[]; assets={}; exclusions=[]
for split in ('original24','cal24'):
 rec={r['id']:r for r in json.load(open(D/(split+'_records.json')))}
 pred=json.load(open(E/(split+'_predictions.json')))
 for f in pred['flight_ids']:
  candidates=list((BASE/f/'report/logs').glob('*/estimate.tum'))
  if not candidates: exclusions.append(f); continue
  est=np.loadtxt(candidates[0]); tw=np.loadtxt(candidates[0].with_name('twist.txt')); zdata=np.load(rec[f]['path']); data={key:zdata[key] for key in ('input_endpoint_times_s','label_gt_body_displacement_m','input_imu_summary_mean_std')};
  with zipfile.ZipFile(H/'pool'/(f+'.zip')) as z:
   ep=json.loads(z.read(f+'/episode.json')); gt=np.loadtxt(io.BytesIO(z.read(f+'/mav0/state_groundtruth_estimate0/data.csv')),delimiter=',',comments='#')
  asset=ep['meta']['flight']['catalog']+':'+ep['meta']['flight']['scene']; assets[f]=asset
  T=np.array(ep['config']['imu']['T_imu_cam']).reshape(4,4); Rbc=T[:3,:3]; lever=T[:3,3]
  assert np.linalg.norm(lever)<1e-12, 'nonzero lever unsupported'
  # TUM camera poses in initial camera coordinates; GT file gives camera poses in world.
  gt_ts=gt[:,0]*1e-9; hi=np.minimum(np.searchsorted(gt_ts,est[:,0]),len(gt_ts)-1); lo=np.maximum(hi-1,0); gt_idx=np.where(abs(gt_ts[lo]-est[:,0])<=abs(gt_ts[hi]-est[:,0]),lo,hi)
  assert np.max(abs(gt_ts[gt_idx]-est[:,0])) <= .002501
  rg=rotation(gt[gt_idx][:,[5,6,7,4]]); re=rotation(est[:,4:8]); r0=rg[0]
  assert len(est)==len(tw) and np.max(abs(est[:,0]-tw[:,0]))<1e-9
  for r in (x for x in pred['rows'] if x['flight_id']==f):
   a,b=r['raw_indices']; ts=np.array(r['timestamps_s']);
   assert b<len(est) and np.max(abs(est[[a,b],0]-ts))<1e-9
   j=r['row_index']; assert np.max(abs(data['input_endpoint_times_s'][j]-ts))<1e-9
   target=data['label_gt_body_displacement_m'][j].astype(float)
   direct=rg[a].T@(gt[gt_idx[b],1:4]-gt[gt_idx[a],1:4]); assert np.linalg.norm(target-direct)<.02
   delta=est[b,1:4]-est[a,1:4]; post=Rbc@re[a].T@delta
   diag=rg[a].T@r0@Rbc@delta
   cv=Rbc@tw[a,1:4]*(ts[1]-ts[0]); net=np.array(r['prediction_body_m'])
   imu=data['input_imu_summary_mean_std'][j]; rows.append(dict(flight=f,asset=asset,split=split,env=rec[f]['setting_class'],a=a,b=b,k=r['horizon_frames'],target=target,post=post,diag=diag,cv=cv,net=net,relative_rotation=Rbc@re[a].T@re[b]@Rbc.T,gravity_body=rg[a].T@np.array([0.,0.,1.]),ang=float(np.linalg.norm(imu[3:6])),acc=float(np.linalg.norm(imu[:3]))))
print('loaded',len(rows),'flights',len(assets),'excluded',len(exclusions),flush=True)
if not rows: raise RuntimeError('no complete flights')
# Scene assignments are held out as entire glb assets. Both frozen panels are diagnostic data, not confirmation.
unique=sorted(set(assets.values()),key=lambda x:hashlib.sha256(x.encode()).hexdigest()); train=set(unique[::2]); test=set(unique[1::2]); print('asset split',len(train),len(test),flush=True)

def metrics(y,p):
 e=p-y;n=np.linalg.norm(e,axis=1);return dict(n=len(y),mean=float(n.mean()),median=float(np.median(n)),rmse_axis=np.sqrt(np.mean(e*e,axis=0)).tolist(),bias=np.mean(e,axis=0).tolist())
result={'schema':'matched-information-v1','flights':assets,'exclusions':exclusions,'train_assets':sorted(train),'test_assets':sorted(test),'horizons':{}}
for k in (5,10):
 rr=[r for r in rows if r['k']==k]; y=np.array([r['target'] for r in rr]); p={z:np.array([r[z] for r in rr]) for z in ('post','diag','cv','net')}; mask=np.array([r['asset'] in test for r in rr]); tr=~mask
 out={'all':{z:metrics(y,v) for z,v in p.items()},'test':{z:metrics(y[mask],v[mask]) for z,v in p.items()}}
 err={z:p[z]-y for z in p}; out['net_post_axis_correlation']=[float(np.corrcoef(err['net'][:,i],err['post'][:,i])[0,1]) for i in range(3)]
 gravity=np.array([r['gravity_body'] for r in rr]); norm=np.linalg.norm(y,axis=1); unit=y/np.maximum(norm[:,None],1e-9)
 out['directional']={}
 for z in ('post','net','cv'):
  e=err[z]; along=np.sum(e*unit,axis=1); vert=np.sum(e*gravity,axis=1)
  out['directional'][z]={'along_rmse':float(np.sqrt(np.mean(along**2))),'perpendicular_rmse':float(np.sqrt(np.mean(np.sum(e*e,axis=1)-along**2))),'vertical_rmse':float(np.sqrt(np.mean(vert**2))),'horizontal_rmse':float(np.sqrt(np.mean(np.sum(e*e,axis=1)-vert**2))),'relative_error_mean_nonzero':float(np.mean(np.linalg.norm(e[norm>.05],axis=1)/norm[norm>.05]))}
 out['net_post_cross_covariance']=np.cov(err['net'].T,err['post'].T)[:3,3:].tolist()
 d=p['net']-p['post']; baseline=p['post']; residual=y-baseline
 scalar=float(np.sum(d[tr]*residual[tr])/np.sum(d[tr]**2)); matrix=np.linalg.lstsq(np.c_[np.ones(tr.sum()),d[tr]],residual[tr],rcond=None)[0]; out['combination']={'scalar_weight':scalar,'scalar_test':metrics(y[mask],baseline[mask]+scalar*d[mask]),'matrix_intercept_and_weights':matrix.tolist(),'matrix_test':metrics(y[mask],baseline[mask]+np.c_[np.ones(mask.sum()),d[mask]]@matrix)}
 for cond, values in [('speed',np.linalg.norm(y,axis=1)/(k*.05)),('angular',np.array([r['ang'] for r in rr])),('accel',np.array([r['acc'] for r in rr])),('post_error',np.linalg.norm(err['post'],axis=1))]:
  cuts=np.quantile(values,[0,.5,.9,1]); out[cond]=[]
  for i in range(3):
   m=(values>=cuts[i]) & ((values<=cuts[i+1]) if i==2 else (values<cuts[i+1]));out[cond].append({'range':[float(cuts[i]),float(cuts[i+1])],**{z:metrics(y[m],p[z][m])['mean'] for z in ('post','net','cv')}})
 out['environment']={env:{z:metrics(y[m],p[z][m]) for z in ('post','net','cv')} for env in sorted(set(r['env'] for r in rr)) if (m:=np.array([r['env']==env for r in rr])).sum()}
 # Successive same-horizon rows overlap at K10; report all, and lag on same flight.
 out['lag1']={}
 for z in ('net','post'):
  xx=[];yy=[]
  for i in range(len(rr)-1):
   if rr[i]['flight']==rr[i+1]['flight'] and rr[i+1]['a']-rr[i]['a']==5: xx.extend(err[z][i]);yy.extend(err[z][i+1])
  out['lag1'][z]=float(np.corrcoef(xx,yy)[0,1])
 result['horizons'][str(k)]=out
lookup={(r['flight'],r['a'],r['b']):r for r in rows if r['k']==5}
composed=[]; direct=[]; targets=[]
for r in (v for v in rows if v['k']==10):
 first=lookup.get((r['flight'],r['a'],r['a']+5)); second=lookup.get((r['flight'],r['a']+5,r['b']))
 if first is not None and second is not None:
  composed.append(first['net']+first['relative_rotation']@second['net']); direct.append(r['net']); targets.append(r['target'])
composed=np.array(composed); direct=np.array(direct); targets=np.array(targets)
result['k10_composition']={'rotation':'production estimated body rotation at K5 endpoints','composed':metrics(targets,composed),'direct':metrics(targets,direct),'direct_vs_composed_mean':float(np.linalg.norm(direct-composed,axis=1).mean()),'axis_error_correlation':[float(np.corrcoef((direct-targets)[:,i],(composed-targets)[:,i])[0,1]) for i in range(3)]} 
control=list((ROOT/'research/translation_epoch74_vsc/fusion/runs/s3v3va-fo-9300553/scores').glob('control-*/s3v3va-fo-9300553/report/logs/*/estimate.tum'))
if control:
 a=np.loadtxt(control[0]); b=np.loadtxt(next((BASE/'s3v3va-fo-9300553/report/logs').glob('*/estimate.tum')))
 result['off_parity']={'flight':'s3v3va-fo-9300553','rows':len(a),'max_abs_difference_tum':float(np.max(abs(a-b)))}
(H/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
np.savez_compressed(H/'matched.npz',**{z:np.array([r[z] for r in rows]) for z in rows[0]})
