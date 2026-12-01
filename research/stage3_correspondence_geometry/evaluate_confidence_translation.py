#!/usr/bin/env python3
"""LOAO confidence scoring versus quality controls on real retained guided tracks."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
import evaluate as ev
import train_confidence as tc
D=Path(__file__).resolve().parent;ROOT=ev.ROOT; g=ev.g

def solve(xyz,rays,R,seed,weight):
 n=len(xyz)
 if n<6:return None,{'status':'too_few_tracks','tracks':n}
 A=np.array([g.skew(b) for b in rays]);q=np.array([-g.skew(b)@(R@x) for b,x in zip(rays,xyz)]);rng=np.random.default_rng(seed);best=np.zeros(n,bool);count=0
 for _ in range(180):
  ix=rng.choice(n,3,replace=False)
  try:t=np.linalg.lstsq(A[ix].reshape(-1,3),q[ix].reshape(-1),rcond=None)[0]
  except np.linalg.LinAlgError:continue
  res=np.linalg.norm(np.cross(rays,xyz@R.T+t),axis=1);inl=res<.22
  if inl.sum()>count:best,count=inl,int(inl.sum())
 if count<6:return None,{'status':'ransac_no_consensus','tracks':n,'inliers':count}
 w=best.astype(float)*weight
 for _ in range(8):
  Aw=A*np.sqrt(w)[:,None,None];qw=q*np.sqrt(w)[:,None];sv=np.linalg.svd(Aw.reshape(-1,3),compute_uv=False)
  if sv[-1]<1e-7:return None,{'status':'rank_deficient','tracks':n}
  t=np.linalg.lstsq(Aw.reshape(-1,3),qw.reshape(-1),rcond=None)[0];res=np.linalg.norm(np.cross(rays,xyz@R.T+t),axis=1);w=np.where(res<.18,1.,.18/np.maximum(res,1e-9))*best*weight
 return t,{'status':'ok','tracks':n,'inliers':count}

def summarize(rows):
 out={}
 for dep in ('learned','exact'):
  for frac in ('0.5','0.75','1.0'):
   names=[f'{dep}_{frac}_{x}' for x in ('confidence_weighted','confidence_uniform','fb_uniform','photo_uniform')];entry={}
   for k in names:
    ok=[r for r in rows if r['arms'][k]['status']=='ok'];entry[k]={'attempted':len(rows),'success':len(ok),'coverage':len(ok)/len(rows) if rows else None,'median_endpoint_m':float(np.median([w['arms'][k]['endpoint_m'] for w in ok])) if ok else None,'median_direction_deg':float(np.median([w['arms'][k]['direction_deg'] for w in ok if w['arms'][k]['direction_deg'] is not None])) if ok else None}
   paired_names=list(dict.fromkeys(names+[f'{dep}_1.0_confidence_uniform']));both=[r for r in rows if all(r['arms'][k]['status']=='ok' for k in paired_names)]
   entry['paired']={'count':len(both),'windows':[r['window_id'] for r in both],'median_endpoint_m':{k:float(np.median([w['arms'][k]['endpoint_m'] for w in both])) if both else None for k in paired_names},'median_direction_deg':{k:float(np.median([w['arms'][k]['direction_deg'] for w in both if w['arms'][k]['direction_deg'] is not None])) if both else None for k in paired_names},'median_retained_tracks':float(np.median([w['arms'][names[0]]['tracks'] for w in both])) if both else None}
   out[dep+'_'+frac]=entry
 return out

def main():
 samplepath=D/'confidence_samples.json';data=json.loads(samplepath.read_text())['samples'];x=np.array([[r[k] for k in tc.FEATURES] for r in data]);y=np.array([r['correct_2px'] for r in data],float);asset=np.array([r['asset_key'] for r in data]);score=np.zeros(len(y));folds={}
 for k in sorted(set(asset)):
  test=asset==k;mu,sd,w=tc.fit(x[~test],y[~test]);score[test]=1/(1+np.exp(-np.clip(np.c_[np.ones(test.sum()),(x[test]-mu)/sd]@w,-30,30)));folds[k]={'train_asset_keys':sorted(set(asset[~test])),'test_samples':int(test.sum())}
 bywindow={}
 for r,s in zip(data,score):bywindow.setdefault(r['window'],[]).append((r,float(s)))
 frozen=json.loads((ev.BASE/'frozen_manifest.json').read_text());records=frozen['val'];ck=ROOT/'research/stage2_depth_full/artifacts/expanded/checkpoint_best.pt';adapter=ev.e.loadmod(ev.BASE/'stage2_adapter.py');model,prov=adapter.load(ck);manifest=ROOT/'research/stage2_depth_full/dataset_manifest_expanded.json';assert ev.e.sha(manifest)==prov['manifest_sha256'];m=json.loads(manifest.read_text());assert not {r['asset_key'] for r in records}&{r['asset_key'] for r in m['splits']['train']}
 rows=[]
 for rec in records:
  eid=rec['id'];assert ev.e.sha(rec['path'])==rec['sha256'];tr=json.loads((ev.BASE/(eid+'.json')).read_text());raw=np.load(g.CACHE/(eid+'.npz'));arr=np.load(rec['path']);_,gt,times=g.read_meta(eid);K=arr['K'].astype(float);Ki=np.linalg.inv(K);Rbc=raw['Tbc'][:3,:3];rbc=raw['Tbc'][:3,3]
  for j,t in enumerate(tr):
   ci=int(arr['cache_frame_indices'][j]);end=ci+2;wid=f'{eid}:{j}:{ci}->{end}';assert wid==t['window_id'];p=np.asarray(t['p']).reshape(-1,2);z=np.asarray(t['depth']);pos0,R0=g.interp_pose(gt,int(times[ci*5]));pos1,R1=g.interp_pose(gt,int(times[end*5]));R=Rbc.T@(raw['Rcum0'][end].T@raw['Rcum0'][ci])@Rbc;lever=R0.T@R1@rbc-rbc;target=R0.T@(pos1-pos0);qq,keep,fb,photo=ev.guided(raw['frames0'][ci],raw['frames0'][end],p,K,R);pred=adapter.predict(model,raw['frames0'][ci],K);dp,valid=g.sample_depth(pred,np.isfinite(pred)&(pred>.1)&(pred<100),p);valid &= np.isfinite(dp)&(dp>.1)&(dp<100)
   ss=bywindow.get(wid,[]); inds=np.array([s[0]['track_index'] for s in ss],int);scores=np.array([s[1] for s in ss]);assert np.array_equal(inds,np.flatnonzero(keep & np.isfinite(fb)&np.isfinite(photo)))
   assert all(abs(fb[i]-s[0]['fb_px'])<1e-5 and abs(photo[i]-s[0]['photometric'])<1e-5 for i,s in zip(inds,ss))
   # Both depth conditions use the same candidate points; no visibility filtering.
   valid0=valid[inds]&np.isfinite(z[inds])&(z[inds]>.1)&(z[inds]<100); inds=inds[valid0];scores=scores[valid0];b1=np.c_[p,np.ones(len(p))]@Ki.T
   row={'window_id':wid,'scene':rec['class'],'flight':eid,'candidate_count':len(inds),'visible_candidates':int(np.asarray(t['visible'],bool)[inds].sum()),'arms':{}}
   for frac in (.5,.75,1.):
    n=int(np.floor(len(inds)*frac)); order={'confidence':np.argsort(-scores,kind='stable')[:n],'fb':np.argsort(fb[inds],kind='stable')[:n],'photo':np.argsort(photo[inds],kind='stable')[:n]}
    for dep,zz in [('learned',dp),('exact',z)]:
     for typ,sort,weighted in [('confidence_weighted','confidence',True),('confidence_uniform','confidence',False),('fb_uniform','fb',False),('photo_uniform','photo',False)]:
      sel=np.sort(order[sort]);ii=inds[sel];rays=np.c_[qq[ii],np.ones(len(ii))]@Ki.T;seed=int.from_bytes(hashlib.sha256((wid+str(frac)+dep).encode()).digest()[:4],'little'); weights=np.maximum(scores[sel],1e-3) if weighted else np.ones(n);t21,diag=solve(b1[ii]*zz[ii,None],rays,R,seed,weights)
      diag['visible_tracks']=int(np.asarray(t['visible'],bool)[ii].sum());diag['correct_2px_tracks']=int(sum(data_item[0]['correct_2px'] for data_item in (ss[k] for k in np.flatnonzero(valid0)[sel])))
      if t21 is not None:
       d=Rbc@(-R.T@t21)-lever;den=np.linalg.norm(d)*np.linalg.norm(target);diag.update(endpoint_m=float(np.linalg.norm(d-target)),direction_deg=float(np.degrees(np.arccos(np.clip(d@target/den,-1,1)))) if den>1e-12 else None)
      row['arms'][f'{dep}_{frac}_{typ}']=diag
   rows.append(row)
  print(eid,flush=True)
 result={'notes':'No GT visibility filtering; common candidate intersection requires source exact and learned depth validity. Confidence trained leaving entire asset out; depth model used VAL for selection. Selection counts identical per window, success can differ. Weight applies to consensus refit only; same RANSAC seed per window, fraction, depth. GT lever correction.','samples_sha256':ev.e.sha(samplepath),'script_sha256':ev.e.sha(__file__),'generator_sha256':ev.e.sha(D/'generate_samples.py'),'trainer_sha256':ev.e.sha(D/'train_confidence.py'),'checkpoint_sha256':ev.e.sha(ck),'folds':folds,'summary':summarize(rows),'by_scene':{s:summarize([r for r in rows if r['scene']==s]) for s in sorted({r['scene'] for r in rows})},'windows':rows}
 (D/'confidence_translation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result['summary'],indent=2))
if __name__=='__main__':main()
