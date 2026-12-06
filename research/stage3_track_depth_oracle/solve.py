#!/usr/bin/env python3
"""Compare track-centered rendered and learned depths on identical tracks."""
import sys,json,hashlib,importlib.util
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); OUT=ROOT/'research/stage3_track_depth_oracle'; DEPTH=ROOT/'research/stage2_depth_full'
sys.path.insert(0,str(ROOT/'research/stage3_depth_translation_geometry')); import prototype as g
torch.set_num_threads(1)
spec=importlib.util.spec_from_file_location('model',DEPTH/'model.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
ck=DEPTH/'artifacts/expanded/checkpoint_best.pt';net=mod.build_model(torch,16,.1,100.);net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['model']);net.eval()
rows=[]
for eid in g.FLIGHTS:
 inp=json.loads((OUT/(eid+'.json')).read_text()); raw=np.load(g.CACHE/(eid+'.npz'));arr=np.load(ROOT/'research/stage2_depth_data/out'/(eid+'.npz'));_,gt,times=g.read_meta(eid);K=arr['K'].astype(float);Ki=np.linalg.inv(K);Rbc=raw['Tbc'][:3,:3];rbc=raw['Tbc'][:3,3]
 for j,rec in enumerate(inp):
  ci=int(arr['cache_frame_indices'][j]);end=ci+2;p=np.asarray(rec['p']).reshape(-1,2);q=np.asarray(rec['q']).reshape(-1,2);z=np.asarray(rec['depth']);vis=np.asarray(rec['visible'],dtype=bool);
  b1=np.c_[p,np.ones(len(p))]@Ki.T;b2=np.c_[q,np.ones(len(q))]@Ki.T
  gray=raw['frames0'][ci].astype(np.float32)/255.;h,w=gray.shape; yy,xx=np.mgrid[:h,:w].astype(np.float32)
  image=torch.from_numpy(np.stack([gray,(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1]])[None].astype(np.float32))
  with torch.no_grad():pred=F.interpolate(torch.exp(net(image))[:,None],size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy()
  dp,validp=g.sample_depth(pred,np.isfinite(pred)&(pred>.1),p); validp &= np.isfinite(dp)&(dp>.1)&(dp<100)
  oracle=vis&np.isfinite(z)&(z>.1)&(z<100);matched=oracle&validp
  pos0,R0=g.interp_pose(gt,int(times[ci*5]));pos1,R1=g.interp_pose(gt,int(times[end*5]));Rgt=(R1@Rbc).T@(R0@Rbc);Rg=Rbc.T@(raw['Rcum0'][end].T@raw['Rcum0'][ci])@Rbc
  lever=R0.T@R1@rbc-rbc; target=R0.T@(pos1-pos0);t_true=(R1@Rbc).T@((pos0+R0@rbc)-(pos1+R1@rbc));cam_delta=-Rgt.T@t_true;sign_check=np.linalg.norm(Rbc@cam_delta-lever-target)
  row={'window_id':rec['window_id'],'scene':eid.split('-')[1],'tracks':len(p),'depth_positive':int((np.isfinite(z)&(z>0)).sum()),'visible':int(vis.sum()),'oracle_in_range':int(oracle.sum()),'matched':int(matched.sum()),'matched_track_indices':np.flatnonzero(matched).tolist(),'sign_extrinsic_closure_m':float(sign_check),'gt_body_m':target.tolist(),'arms':{}}
  for name,zz,mask,R in [('oracle_gt',z,oracle,Rgt),('oracle_gyro',z,oracle,Rg),('matched_oracle_gt',z,matched,Rgt),('matched_oracle_gyro',z,matched,Rg),('matched_learned_gt',dp,matched,Rgt),('matched_learned_gyro',dp,matched,Rg),('learned_gt',dp,validp,Rgt),('learned_gyro',dp,validp,Rg)]:
   ids=np.flatnonzero(mask);seed=int.from_bytes(hashlib.sha256((rec['window_id']+('matched' if name.startswith('matched_') else name)).encode()).digest()[:4],'little');test,diag=g.solve_translation(b1[ids]*zz[ids,None],b2[ids],R,seed)
   if test is not None:
    d=Rbc@(-R.T@test)-lever;norm=np.linalg.norm(d-target);diag.update(error_m=float(norm),direction_deg=float(np.degrees(np.arccos(np.clip(d@target/max(np.linalg.norm(d)*np.linalg.norm(target),1e-12),-1,1)))),speed_error_mps=float(norm/((times[end*5]-times[ci*5])*1e-9)),displacement=d.tolist())
   row['arms'][name]=diag
  rows.append(row)
def summarize(rs):
 out={}
 for arm in rows[0]['arms']:
  a=[x['arms'][arm] for x in rs if x['arms'][arm]['status']=='ok'];out[arm]={'success':len(a),'attempted':len(rs),'median_error_m':float(np.median([x['error_m'] for x in a])) if a else None,'median_direction_deg':float(np.median([x['direction_deg'] for x in a])) if a else None}
 for rot in ('gt','gyro'):
  keys=('matched_oracle_'+rot,'matched_learned_'+rot);a=[x for x in rs if all(x['arms'][k]['status']=='ok' for k in keys)];out['paired_'+rot]={'windows':[x['window_id'] for x in a],'count':len(a),'oracle_median_m':float(np.median([x['arms'][keys[0]]['error_m'] for x in a])) if a else None,'learned_median_m':float(np.median([x['arms'][keys[1]]['error_m'] for x in a])) if a else None}
 return out
result={'status':'complete','windows':rows,'summary':summarize(rows),'by_scene':{s:summarize([x for x in rows if x['scene']==s]) for s in ('fo','ro','wa')}}
(OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'summary':result['summary'],'by_scene':result['by_scene']},indent=2))
