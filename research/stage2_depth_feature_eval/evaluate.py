#!/usr/bin/env python3
"""Bounded sparse depth diagnostic on cached VAL frames (detector proxy)."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import sys, json, glob, math, argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'stage2_depth_full'))
from model import build_model

ROOT=Path(__file__).resolve().parents[1] / 'stage2_depth_full'
OUT=Path(__file__).resolve().parent
torch.set_num_threads(1)

def run(checkpoint, stage):
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    net=build_model(torch); net.load_state_dict(ck['model']); net.eval()
    manifest=ROOT/f'dataset_manifest_{stage}.json'
    if not manifest.exists(): manifest=ROOT/'dataset_manifest_bootstrap.json'
    roster=json.loads(manifest.read_text())['splits']['val']
    assets=[]
    for rec in roster:
        f=Path(rec['path'])
        if not f.exists(): raise FileNotFoundError(f"required fixed VAL asset missing: {f}")
        digest=hashlib.sha256(f.read_bytes()).hexdigest()
        if digest != rec['sha256']: raise RuntimeError(f"VAL asset hash mismatch: {f}")
        assets.append((f,rec))
    metrics=[]; bins={}
    for path,rec in assets:
        a=np.load(path); meta=json.loads(Path(rec['receipt_path']).read_text())
        K=np.asarray(meta['K_128x96'],np.float32); asset=path.stem; per=[]
        for j in range(len(a['rgb'])):
            gray=np.asarray(a['rgb'][j],np.uint8); z=np.asarray(a['depth'][j],np.float32)
            valid=np.asarray(a['valid'][j],bool); edge=np.asarray(a['edge'][j],bool)
            xx=np.tile(np.arange(128,dtype=np.float32),(96,1)); yygrid=np.tile(np.arange(96,dtype=np.float32)[:,None],(1,128))
            inp=np.stack([gray.astype(np.float32)/255.,
                          (xx-K[0,2])/K[0,0], (yygrid-K[1,2])/K[1,1]],0).astype(np.float32)[None]
            with torch.inference_mode(): pred=np.exp(net(torch.from_numpy(inp)).numpy()[0])
            # Explicit detector proxy: independent goodFeaturesToTrack corners, not frontend tracks.
            pts=cv2.goodFeaturesToTrack(gray, maxCorners=80, qualityLevel=.01,
                     minDistance=5, blockSize=3, useHarrisDetector=False)
            if pts is None: pts=np.empty((0,1,2),np.float32)
            uv=pts[:,0,:]; u,v=uv[:,0],uv[:,1]
            inside=(u>=1)&(u<127)&(v>=1)&(v<95)
            ui=np.clip(np.rint(u).astype(int),0,127); vi=np.clip(np.rint(v).astype(int),0,95)
            # Reject an explicit 3x3 neighborhood around depth discontinuities and invalid pixels.
            bad=(cv2.dilate(edge.astype(np.uint8),np.ones((3,3),np.uint8))>0) | (cv2.dilate((~valid).astype(np.uint8),np.ones((3,3),np.uint8))>0)
            center_ok=inside & valid[vi,ui] & np.isfinite(z[vi,ui]) & (z[vi,ui]>.1)
            boundary_ok=center_ok & ~bad[vi,ui]
            keep=boundary_ok
            # Output centers are at input coords (2*x+0.5, 2*y+0.5); map input pixels accordingly.
            oy=np.clip((v[keep]+.5)/2-.5,0,47); ox=np.clip((u[keep]+.5)/2-.5,0,63)
            y0=np.floor(oy).astype(int); x0=np.floor(ox).astype(int); y1=np.minimum(y0+1,47); x1=np.minimum(x0+1,63)
            dy=oy-y0; dx=ox-x0
            pp=(pred[y0,x0]*(1-dx)*(1-dy)+pred[y0,x1]*dx*(1-dy)+pred[y1,x0]*(1-dx)*dy+pred[y1,x1]*dx*dy)
            yy=z[vi[keep],ui[keep]].astype(float)
            if len(yy):
                ratio=pp/yy; absrel=np.abs(ratio-1); logerr=np.log(np.maximum(pp,1e-6)/yy)
                scale=float(np.median(yy/pp)); ps=pp*scale
                row={'asset':asset,'frame':j,'n_detected':int(len(uv)),'n_used':int(len(yy)),
                     'coverage':float(len(yy)/max(1,len(uv))), 'abs_rel':float(absrel.mean()),
                     'signed_rel_bias':float((ratio-1).mean()),'median_ratio_pred_gt':float(np.median(ratio)),
                     'log_rmse':float(np.sqrt(np.mean(logerr**2))),
                     'inverse_depth_mae':float(np.mean(np.abs(1/pp-1/yy))),
                     'per_frame_oracle_scale':scale,'scaled_abs_rel':float(np.mean(np.abs(ps/yy-1))),
                     'gt_depth_median':float(np.median(yy))}
                for name,mask in [('near',yy<5),('mid', (yy>=5)&(yy<20)),('far',yy>=20)]:
                    if mask.any(): row['depth_'+name+'_abs_rel']=float(absrel[mask].mean())
            else:
                row={'asset':asset,'frame':j,'n_detected':int(len(uv)),'n_center_valid':int(center_ok.sum()),
                     'n_used':0,'coverage':0.0,'boundary_rejected':int(center_ok.sum()-boundary_ok.sum()),
                     'gt_depth_median':None}
            row['n_center_valid']=int(center_ok.sum()); row['boundary_rejected']=int(center_ok.sum()-boundary_ok.sum())
            row['target_range_rejected']=int((boundary_ok & ((z[vi,ui]<=.1)|(z[vi,ui]>100))).sum())
            per.append(row); metrics.append(row)
        a.close()
    def aggregate(rows):
        if not rows:return {}
        keys=['abs_rel','signed_rel_bias','median_ratio_pred_gt','log_rmse','inverse_depth_mae','per_frame_oracle_scale','scaled_abs_rel']
        detected=sum(x['n_detected'] for x in rows)
        return {'frames':len(rows),'features':sum(x['n_used'] for x in rows),
                'detected':detected,'depth_accepted_coverage':float(sum(x['n_used'] for x in rows)/max(1,detected)),
                'boundary_rejected':sum(x['boundary_rejected'] for x in rows),
                **{k:float(np.mean([x[k] for x in rows if k in x])) for k in keys if any(k in x for x in rows)}}
    byasset={p.stem:aggregate([x for x in metrics if x['asset']==p.stem]) for p,_ in assets}
    byclass={c:aggregate([x for x in metrics if next(r['class'] for _,r in assets if _.stem==x['asset'])==c]) for c in sorted({r['class'] for _,r in assets})}
    usable=[x for x in metrics if x['n_used']]
    equal_asset={k:float(np.mean([v[k] for v in byasset.values() if v.get('features',0)>0])) for k in ['abs_rel','signed_rel_bias','log_rmse','scaled_abs_rel']}
    result={'schema':1,'stage':stage,'checkpoint':str(checkpoint),'checkpoint_sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),'checkpoint_epoch':ck.get('epoch'),
      'validation_assets':len(assets),'asset_ids':[r['id'] for _,r in assets], 'method':'cached-frame Shi-Tomasi/goodFeaturesToTrack detector proxy; NOT estimator/MSCKF tracked features',
      'coordinates':'integer pixel centers at cached 128x96; K from paired per-asset JSON; prediction bilinear at output-cell centers (2x+0.5,2y+0.5)',
      'ground_truth':'nearest integer pixel; require valid center and no invalid/edge pixel in 3x3 neighborhood; no scale fit except explicitly labeled per-frame oracle diagnostic',
      'coverage_denominator':'detected proxy corners in image; reports accepted depth subset',
      'aggregate':aggregate(metrics),'equal_asset_mean':equal_asset,'by_class':byclass,'by_asset':byasset,'frames':metrics}
    out=OUT/f'{stage}_results.json'; tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2)); tmp.replace(out)
    print(json.dumps({'stage':stage,'aggregate':result['aggregate'],'by_asset':byasset,'output':str(out)},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--stage',required=True);x=p.parse_args();run(x.checkpoint,x.stage)
