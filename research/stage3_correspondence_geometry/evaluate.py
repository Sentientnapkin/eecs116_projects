#!/usr/bin/env python3
"""Fixed-track correspondence/depth factorial diagnostic; no rendering or training."""
import sys,json,hashlib,importlib.util
from pathlib import Path
import numpy as np, cv2
ROOT=Path(__file__).resolve().parents[2]; BASE=ROOT/'research/stage3_depth_geometry_eval'; OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('depth_geometry_evaluate',BASE/'evaluate.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
sys.path.insert(0,str(ROOT/'research/stage3_depth_translation_geometry')); import prototype as g
cv2.setNumThreads(1)

def guided(a,b,p,K,R):
    h,w=a.shape; Ki=np.linalg.inv(K); ray=np.c_[p,np.ones(len(p))]@Ki.T@R.T; proj=ray@K.T
    good=np.isfinite(proj).all(axis=1)&(proj[:,2]>0); initial=np.zeros_like(p); initial[good]=proj[good,:2]/proj[good,2,None]; good &= (initial[:,0]>=0)&(initial[:,0]<w)&(initial[:,1]>=0)&(initial[:,1]<h)
    q=np.full_like(p,np.nan); fb=np.full(len(p),np.nan); residual=np.full(len(p),np.nan); keep=np.zeros(len(p),bool)
    ix=np.flatnonzero(good)
    if len(ix):
        p0=p[ix].astype('float32').reshape(-1,1,2); qi=initial[ix].astype('float32').reshape(-1,1,2)
        v,s,err=cv2.calcOpticalFlowPyrLK(a,b,p0,qi,winSize=(21,21),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,criteria=(3,30,.01))
        back,sb,_=cv2.calcOpticalFlowPyrLK(b,a,v,None,winSize=(21,21),maxLevel=3,criteria=(3,30,.01))
        q[ix]=v[:,0]; fb[ix]=np.linalg.norm(back[:,0]-p[ix],axis=1); residual[ix]=err[:,0]
        keep[ix]=(s[:,0]>0)&(sb[:,0]>0)&(fb[ix]<1.2)&(q[ix,0]>=1)&(q[ix,0]<w-1)&(q[ix,1]>=1)&(q[ix,1]<h-1)
    return q,keep,fb,residual

def stats(vals):
    x=np.asarray(vals,float);x=x[np.isfinite(x)];return {'count':int(len(x)),'median':float(np.median(x)) if len(x) else None,'p90':float(np.percentile(x,90)) if len(x) else None}
def summarize(rows):
    out={}
    for name in ('klt','guided','exact'):
        r=[w['matches'][name] for w in rows]; n=sum(v['total'] for v in r); visible=sum(v['visible'] for v in r); retained=sum(v['retained'] for v in r); rv=sum(v['retained_visible'] for v in r); errors=sum((v['visible_errors_px'] for v in r),[])
        out[name]={'source_points':n,'visible':visible,'retained':retained,'retained_visible':rv,'retention':retained/n if n else None,'visible_retention':rv/visible if visible else None,'retained_visibility_precision':rv/retained if retained else None,'visible_pixel_error':stats(errors),'visible_within_2px':sum(x<=2 for x in errors)/len(errors) if errors else None}
    for corr in ('klt','guided','exact'):
      for depth in ('exact','learned'):
       for rot in ('gt','gyro'):
        key=f'{corr}_{depth}_{rot}'; ok=[w['arms'][key] for w in rows if w['arms'][key]['status']=='ok'];out[key]={'success':len(ok),'attempted':len(rows),'coverage':len(ok)/len(rows) if rows else 0,'endpoint_m':stats([x['error_m'] for x in ok]),'direction_deg':stats([x['direction_deg'] for x in ok if x['direction_deg'] is not None])}
    for rot in ('gt','gyro'):
      keys=[f'{c}_{d}_{rot}' for c in ('klt','guided','exact') for d in ('exact','learned')]; both=[w for w in rows if all(w['arms'][k]['status']=='ok' for k in keys)]
      out['paired_all_'+rot]={'count':len(both),'windows':[w['window_id'] for w in both], 'median_endpoint_m':{k:stats([w['arms'][k]['error_m'] for w in both])['median'] for k in keys},'median_direction_deg':{k:stats([w['arms'][k]['direction_deg'] for w in both if w['arms'][k]['direction_deg'] is not None])['median'] for k in keys}}
    return out

def main():
 frozen=json.loads((BASE/'frozen_manifest.json').read_text());records=frozen['val']; ck=ROOT/'research/stage2_depth_full/artifacts/expanded/checkpoint_best.pt';adapter=e.loadmod(BASE/'stage2_adapter.py');model,prov=adapter.load(ck)
 manifest=ROOT/'research/stage2_depth_full/dataset_manifest_expanded.json'; assert e.sha(manifest)==prov['manifest_sha256']; m=json.loads(manifest.read_text()); held={r['asset_key'] for r in records}; assert not held & {r['asset_key'] for r in m['splits']['train']}; assert held=={r['asset_key'] for r in m['splits']['val']}
 rows=[]
 for rec in records:
  eid=rec['id']; assert e.sha(rec['path'])==rec['sha256']; tr=json.loads((BASE/(eid+'.json')).read_text());raw=np.load(g.CACHE/(eid+'.npz'));arr=np.load(rec['path']);_,gt,times=g.read_meta(eid);K=arr['K'].astype(float);Ki=np.linalg.inv(K);Rbc=raw['Tbc'][:3,:3];rbc=raw['Tbc'][:3,3]
  assert len(tr)==len(arr['cache_frame_indices'])
  for j,t in enumerate(tr):
   ci=int(arr['cache_frame_indices'][j]);end=ci+2;wid=f'{eid}:{j}:{ci}->{end}';assert t['window_id']==wid
   p=np.asarray(t['p']).reshape(-1,2);q=np.asarray(t['q']).reshape(-1,2);true=np.asarray(t['projected']).reshape(-1,2);z=np.asarray(t['depth']);vis=np.asarray(t['visible'],bool)&np.isfinite(true).all(axis=1);a,b=raw['frames0'][ci],raw['frames0'][end]
   pos0,R0=g.interp_pose(gt,int(times[ci*5]));pos1,R1=g.interp_pose(gt,int(times[end*5]));Rgt=(R1@Rbc).T@(R0@Rbc);Rg=Rbc.T@(raw['Rcum0'][end].T@raw['Rcum0'][ci])@Rbc;lever=R0.T@R1@rbc-rbc;target=R0.T@(pos1-pos0)
   qq,keep,fb,photo=guided(a,b,p,K,Rg); pred=adapter.predict(model,a,K);dp,valid=g.sample_depth(pred,np.isfinite(pred)&(pred>.1)&(pred<100),p);valid &= np.isfinite(dp)&(dp>.1)&(dp<100);common=vis&np.isfinite(z)&(z>.1)&(z<100)&valid
   row={'window_id':wid,'flight_id':eid,'scene':rec['class'],'common_track_count':int(common.sum()),'matches':{},'arms':{}}
   b1=np.c_[p,np.ones(len(p))]@Ki.T
   for name,qv,ret in [('klt',q,np.ones(len(p),bool)),('guided',qq,keep),('exact',true,vis)]:
    err=np.linalg.norm(qv-true,axis=1); rv=ret&vis; row['matches'][name]={'total':len(p),'visible':int(vis.sum()),'retained':int(ret.sum()),'retained_visible':int(rv.sum()),'visible_errors_px':err[rv].tolist()}
    # Same source tracks and depth validity for all arms; match rejection is retained.
    mask=common&ret&np.isfinite(qv).all(axis=1);ids=np.flatnonzero(mask);b2=np.c_[qv[ids],np.ones(len(ids))]@Ki.T
    for depth,zz in [('exact',z),('learned',dp)]:
     for rot,R in [('gt',Rgt),('gyro',Rg)]:
      seed=int.from_bytes(hashlib.sha256((wid+rot).encode()).digest()[:4],'little');t21,diag=g.solve_translation(b1[ids]*zz[ids,None],b2,R,seed)
      if t21 is not None:
       d=Rbc@(-R.T@t21)-lever;den=np.linalg.norm(d)*np.linalg.norm(target);diag.update(error_m=float(np.linalg.norm(d-target)),direction_deg=float(np.degrees(np.arccos(np.clip(d@target/den,-1,1)))) if den>1e-12 else None)
      row['arms'][f'{name}_{depth}_{rot}']=diag
   rows.append(row)
  print(eid,flush=True)
 result={'status':'complete','notes':'Source points are KLT survivors; oracle visibility and exact projection use ground truth. Geometry uses common visible valid-depth points; this is an oracle decomposition, not deployable coverage. Gyro lever arm uses GT rotation.','checkpoint_sha256':e.sha(ck),'checkpoint_provenance':prov,'manifest_sha256':e.sha(BASE/'frozen_manifest.json'),'track_sha256':{r['id']:e.sha(BASE/(r['id']+'.json')) for r in records},'evaluator_sha256':e.sha(__file__),'summary':summarize(rows),'by_scene':{s:summarize([w for w in rows if w['scene']==s]) for s in sorted({w['scene'] for w in rows})},'windows':rows}
 (OUT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result['summary'],indent=2))
if __name__=='__main__':main()
