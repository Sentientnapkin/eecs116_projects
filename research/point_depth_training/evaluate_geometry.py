#!/usr/bin/env python3
"""Selected validation geometry: same KLT/visibility tracks for point models."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
import train as shared
from train_compact import CompactPointNet
ROOT=shared.ROOT;HERE=Path(__file__).resolve().parent;GEO=shared.GEO;DEPTH=shared.DEPTH;core=shared.core
sys.path.insert(0,str(ROOT/'research/stage3_depth_translation_geometry'));import prototype as g

def main():
 m=core.read_manifest({'data_root':str(DEPTH),'config_path':str(DEPTH/'config.json'),'stage_manifests':{'expanded':str(DEPTH/'dataset_manifest_expanded.json')}},'expanded');base=DEPTH/'artifacts/expanded/checkpoint_best.pt';ck=torch.load(base,map_location='cpu',weights_only=False);basehash=shared.sha(base);assert ck['manifest_sha256']==m['manifest_sha256'];models={'expanded':shared.PointNet(),'point_expanded':shared.PointNet(),'point_compact':CompactPointNet()};models['expanded'].backbone.load_state_dict(ck['model']);sources={'expanded':base}
 for name,folder in [('point_expanded','artifacts'),('point_compact','artifacts_compact')]:
  p=HERE/folder/'best.pt';s=torch.load(p,map_location='cpu',weights_only=False);assert s['manifest_sha256']==m['manifest_sha256'] and s['base_sha256']==basehash;models[name].load_state_dict(s['model']);sources[name]=p
 for model in models.values():model.eval()
 store=core.ShardStore(8);rows=[];yy,xx=np.mgrid[:96,:128].astype(np.float32)
 for rec in m['val']:
  eid=rec['id'];a=store.get(rec);inputs=json.loads((GEO/(eid+'.json')).read_text());raw=np.load(g.CACHE/(eid+'.npz'));_,gt,times=g.read_meta(eid);Rbc=raw['Tbc'][:3,:3];rbc=raw['Tbc'][:3,3]
  for j,track in enumerate(inputs):
   ci=int(a['cache_frame_indices'][j]);end=ci+2;wid=f'{eid}:{j}:{ci}->{end}';assert track['window_id']==wid;p=np.asarray(track['p']).reshape(-1,2);q=np.asarray(track['q']).reshape(-1,2);z=np.asarray(track['depth']);valid=np.asarray(track['visible'],bool)&np.isfinite(z)&(z>.1)&(z<100);K=core._K_for_frame(a,j);Ki=np.linalg.inv(K);im=a['gray'][j].astype(np.float32)/255.;x=torch.from_numpy(np.stack((im,(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1]))[None]);pt=torch.from_numpy(p.astype(np.float32)[None]);pred={}
   with torch.no_grad():
    for name,model in models.items():pred[name]=np.exp(model(x,pt)[0].numpy())
   ids=np.flatnonzero(valid & np.logical_and.reduce([np.isfinite(v)&(v>.1)&(v<100) for v in pred.values()]));b1=np.c_[p[ids],np.ones(len(ids))]@Ki.T;b2=np.c_[q[ids],np.ones(len(ids))]@Ki.T;pos0,R0=g.interp_pose(gt,int(times[ci*5]));pos1,R1=g.interp_pose(gt,int(times[end*5]));Rg=Rbc.T@(raw['Rcum0'][end].T@raw['Rcum0'][ci])@Rbc;lever=R0.T@R1@rbc-rbc;target=R0.T@(pos1-pos0);row={'window_id':wid,'scene':rec.get('setting_class'),'tracks':len(ids),'arms':{}}
   for name,zz in pred.items():
    seed=int.from_bytes(hashlib.sha256((wid+'point_depth_eval').encode()).digest()[:4],'little');t,diag=g.solve_translation(b1*zz[ids,None],b2,Rg,seed)
    if t is not None:
     d=Rbc@(-Rg.T@t)-lever;den=np.linalg.norm(d)*np.linalg.norm(target);diag.update(endpoint_m=float(np.linalg.norm(d-target)),direction_deg=float(np.degrees(np.arccos(np.clip(d@target/den,-1,1)))) if den>1e-12 else None)
    row['arms'][name]=diag
   rows.append(row)
  print(eid,flush=True)
 def stats(rr):
  ok=[r for r in rr if all(r['arms'][name]['status']=='ok' for name in models)];return {'attempted':len(rr),'paired_success':len(ok),'windows':[r['window_id'] for r in ok],'median_endpoint_m':{n:float(np.median([r['arms'][n]['endpoint_m'] for r in ok])) if ok else None for n in models},'median_direction_deg':{n:float(np.median([r['arms'][n]['direction_deg'] for r in ok if r['arms'][n]['direction_deg'] is not None])) if ok else None for n in models}}
 result={'notes':'Selected VAL8 and KLT-surviving oracle-visible tracks, exact-source-depth-valid mask; gyro rotation and GT lever-arm rotation; shared solver seeds, identical source points, paired successful windows. Not deployment coverage or independent test.','manifest_sha256':m['manifest_sha256'],'checkpoints_sha256':{k:shared.sha(v) for k,v in sources.items()},'evaluator_sha256':shared.sha(__file__),'summary':stats(rows),'by_scene':{s:stats([r for r in rows if r['scene']==s]) for s in sorted({r['scene'] for r in rows})},'windows':rows};shared.js(HERE/'geometry_eval.json',result);print(json.dumps(result['summary'],indent=2))
if __name__=='__main__':main()
