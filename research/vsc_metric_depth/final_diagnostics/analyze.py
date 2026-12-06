#!/usr/bin/env python3
"""Check factor equivalence on real pre-gate candidates and synthetic rank cases."""
from pathlib import Path
import csv,json
import numpy as np
from decompose import check,decompose,update
HERE=Path(__file__).resolve().parent

def unpack(v):
 m,d,frame,anchor,n,u,vv,z,sigma=v[:9];m=int(m);d=int(d);k=9
 f=v[k:k+m*3].reshape(m,3)/sigma;k+=m*3
 x=v[k:k+m*d].reshape(m,d)/sigma;k+=m*d
 r=v[k:k+m]/sigma;k+=m
 p=v[k:k+d*d].reshape(d,d)
 return int(frame),int(anchor),int(n),f,x,r,p

def main():
 rows=[];rng=np.random.default_rng(116);synthetic=[]
 for rank in (0,1,2,3):
  for independent in (False,True):
   for repeat in range(20):
    b=rng.normal(size=(12,rank))@rng.normal(size=(rank,3));bx=rng.normal(size=(12,9));br=rng.normal(size=12)
    df=(rng.normal(size=12)@b) if not independent else rng.normal(size=3)
    dx=rng.normal(size=9);dr=rng.normal();a=rng.normal(size=(9,9));p=a@a.T
    res=check(b,bx,br,df,dx,dr,p);res.update(expected_rank=rank,independent_depth=independent);synthetic.append(res)
 for path in sorted((HERE/'captures').glob('*.npz')):
  data=np.load(path)
  for key in data:
   frame,anchor,n,f,x,r,p=unpack(data[key]);b,br,cond,rank=decompose(f[:-1],x[:-1],r[:-1],f[-1],x[-1],r[-1]);c=check(f[:-1],x[:-1],r[:-1],f[-1],x[-1],r[-1],p)
   if cond:
    h,e=cond;db,pb=update(p,b,br); variance=1+h@pb@h; innovation=e-h@db;delta=pb@h*innovation/variance
    c.update(conditional_innovation=float(innovation),conditional_variance=float(variance),conditional_nis=float(innovation**2/variance),increment_norm=float(np.linalg.norm(delta)),increment_position_m=float(np.linalg.norm(delta[6:9])),increment_velocity_mps=float(np.linalg.norm(delta[3:6])),increment_rotation_rad=float(np.linalg.norm(delta[:3])),cov_trace_reduction=float(np.trace(pb)-np.trace(pb-np.outer(pb@h,pb@h)/variance)))
   c.update(episode=path.stem,frame=frame,anchor=anchor,observations=n);rows.append(c)
 with (HERE/'factors.csv').open('w',newline='') as f:
  if rows:
   writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
 def maxima(items):return {k:max(x[k] for x in items) for k in ('info_error','rhs_error','delta_error','cov_error')}
 # Construct a joint gauge: Hx*g = Hf*q. Both projections must annihilate it.
 gauge_max=0.0
 for _ in range(40):
  bf=rng.normal(size=(12,3)); df=rng.normal(size=3);g=rng.normal(size=9);q=rng.normal(size=3)
  bx=rng.normal(size=(12,9)); bx+=np.outer(bf@q-bx@g,g)/(g@g)
  dx=rng.normal(size=9); dx+=(df@q-dx@g)*g/(g@g)
  hb,_,cond,_=decompose(bf,bx,np.zeros(12),df,dx,0.)
  gauge_max=max(gauge_max,float(np.max(np.abs(hb@g))),abs(float(cond[0]@g)))
 summary={'synthetic_gauge_max':gauge_max,'synthetic_count':len(synthetic),'synthetic_max_errors':maxima(synthetic),'synthetic_rank_failures':sum(x['rank']!=x['expected_rank'] for x in synthetic),'synthetic_augmented_rank_increase':sum(x['augmented_rank']>x['rank'] for x in synthetic),'flights':{}}
 for eid in sorted({r['episode'] for r in rows}):
  rs=[r for r in rows if r['episode']==eid];summary['flights'][eid]={'candidates':len(rs),'max_errors':maxima(rs),'rank_counts':{str(k):sum(r['rank']==k for r in rs) for k in range(4)},'median_conditional_nis':float(np.median([r['conditional_nis'] for r in rs if r['conditional_exists']])),'median_increment_position_m':float(np.median([r['increment_position_m'] for r in rs if r['conditional_exists']])),'median_increment_velocity_mps':float(np.median([r['increment_velocity_mps'] for r in rs if r['conditional_exists']])),'unique_anchor_clones':len({r['anchor'] for r in rs}),'max_candidates_per_anchor':max(sum(x['anchor']==r['anchor'] for x in rs) for r in rs)}
 (HERE/'factor_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
