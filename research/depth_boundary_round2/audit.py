#!/usr/bin/env python3
"""Geometric audit of depth edge-mask coverage on frozen val shards and MSCKF tracks."""
import json, math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'stage2_depth_full'
TRACKS=HERE.parent/'stage2_depth_feature_eval/msckf_e1/snace6e1_track_dump.json'
MANIFEST=ROOT/'dataset_manifest_expanded.json'
OUT=HERE/'audit_results.json'

def fit_patch(z,valid,K,cx,cy,r=2):
    h,w=z.shape; xi=int(np.floor(cx+.5)); yi=int(np.floor(cy+.5))
    x0=max(0,xi-r); x1=min(w,xi+r+1); y0=max(0,yi-r); y1=min(h,yi+r+1)
    yy,xx=np.mgrid[y0:y1,x0:x1]; zz=z[y0:y1,x0:x1]; vv=valid[y0:y1,x0:x1]&np.isfinite(zz)&(zz>0)
    n=int(vv.sum())
    if n<8:return {'n':n,'plane_rms_rel':None,'plane_p90_rel':None,'range_rel':None,'max_adjacent_jump_rel':None,'largest_depth_gap_rel':None}
    fx,fy=K[0,0],K[1,1]; ox,oy=K[0,2],K[1,2]
    X=(xx[vv]-ox)*zz[vv]/fx;Y=(yy[vv]-oy)*zz[vv]/fy;Z=zz[vv]
    P=np.column_stack([X,Y,Z]); center=np.median(P,axis=0); _,_,V=np.linalg.svd(P-center,full_matrices=False); normal=V[-1]
    resid=np.abs((P-center)@normal); medz=float(np.median(Z))
    vals=[]
    for a,b in ((zz[:,:-1],zz[:,1:]),(zz[:-1,:],zz[1:,:])):
        va=np.isfinite(a)&(a>0); vb=np.isfinite(b)&(b>0); both=va&vb
        if both.any(): vals.extend((np.abs(a[both]-b[both])/np.minimum(a[both],b[both])).tolist())
    sv=np.sort(Z); gaps=np.diff(sv); gap=float(gaps.max()/max(medz,1e-8)) if len(gaps) else 0.
    return {'n':n,'plane_rms_rel':float(np.sqrt(np.mean(resid**2))/medz),'plane_p90_rel':float(np.percentile(resid,90)/medz),
            'range_rel':float((np.percentile(Z,95)-np.percentile(Z,5))/medz),
            'max_adjacent_jump_rel':float(max(vals,default=0.)), 'largest_depth_gap_rel':gap}

def main():
    manifest=json.loads(MANIFEST.read_text()); tracks=json.loads(TRACKS.read_text())['tracks_by_asset']
    byid={r['id']:r for r in manifest['splits']['val']}; all_assets={}; samples=[]; frame_stats=[]; label_arrays={}
    for sid,rec in byid.items():
        p=Path(rec['path'])
        with np.load(p,allow_pickle=False) as a:
            z=a['depth'].astype(np.float32); v=a['valid'].astype(bool); edge=a['edge'].astype(bool); K=a['K'].astype(float); indices=a['source_camera_indices'].astype(int)
            assert z.shape==v.shape==edge.shape and z.shape[0]==len(indices)
            rangeok=np.isfinite(z)&(z>=.1)&(z<=100); use=v&rangeok
            frame_edge=[]
            for j in range(len(z)):
                frame_edge.append(float((edge[j]&use[j]).sum()/max(1,use[j].sum())))
            asset={'class':rec['class'],'shard':str(p),'source_indices':indices.tolist(),'frames':len(z),
                   'valid_pixels':int(v.sum()),'in_range_valid_pixels':int(use.sum()),'edge_marked_valid_inrange':int((edge&use).sum()),
                   'edge_fraction_of_valid_inrange':float((edge&use).sum()/max(1,use.sum())),
                   'train_eligible_fraction_before_pool':float((use&~edge).sum()/max(1,use.sum())),
                   'frame_edge_fraction_mean':float(np.mean(frame_edge))}
            all_assets[sid]=asset
            label_arrays[sid]={'gray':a['rgb'].astype(np.float32)/255.,'z':z,'v':v,'edge':edge,'K':K,'indices':indices}
            if sid not in tracks: continue
            recframe={int(f):f for f in indices}
            for frame_text,item in tracks[sid].items():
                frame=int(frame_text)
                # Saved raw camera index is the authoritative label-frame correspondence.
                js=np.flatnonzero(indices==frame)
                if len(js)!=1: raise RuntimeError(f'{sid}: raw index {frame} not found uniquely in labels {indices.tolist()}')
                j=int(js[0]); h,w=z.shape[1:]
                for t in item['tracks']:
                    x=(float(t['x_px'])+.5)*w/float(item['width'])-.5; y=(float(t['y_px'])+.5)*h/float(item['height'])-.5
                    xi=int(np.floor(x+.5));yi=int(np.floor(y+.5)); inside=0<=xi<w and 0<=yi<h
                    if not inside: continue
                    y0=max(0,yi-1);y1=min(h,yi+2);x0=max(0,xi-1);x1=min(w,xi+2)
                    patchv=v[j,y0:y1,x0:x1]; patche=edge[j,y0:y1,x0:x1]
                    center_valid=bool(v[j,yi,xi] and np.isfinite(z[j,yi,xi]) and z[j,yi,xi]>0)
                    bad_range=bool(center_valid and not(.1<=z[j,yi,xi]<=100))
                    blocked=bool(center_valid and (patche.any() or (~patchv).any()) and not bad_range)
                    geom=fit_patch(z[j],v[j],K,x,y)
                    samples.append({'asset':sid,'class':rec['class'],'raw_frame':frame,'label_frame':j,'slot':t['slot'],'track_obs':t['clone_observations_retained'],
                        'x128':x,'y96':y,'center_valid':center_valid,'center_z_m':float(z[j,yi,xi]) if center_valid else None,
                        'edge_center':bool(edge[j,yi,xi]),'edge_or_invalid_3x3':bool(patche.any() or (~patchv).any()),
                        'blocked_by_current_rule':blocked,'valid_3x3_count':int(patchv.sum()),'edge_3x3_count':int(patche.sum()),
                        'invalid_3x3_count':int((~patchv).sum()),
                        'would_accept_without_edge_but_require_valid_3x3':bool(center_valid and not bad_range and patchv.all()),
                        **geom})
    # Score every frozen estimator track under independent center, valid-neighborhood,
    # and current strict-boundary masks. Inference is CPU-only and checkpoints immutable.
    import torch, sys
    sys.path.insert(0,str(ROOT)); from model import build_model
    torch.set_num_threads(1)
    model_scores={}
    for stage in ('bootstrap','expanded'):
        ckpath=ROOT/'artifacts'/stage/'checkpoint_best.pt'
        ck=torch.load(ckpath,map_location='cpu',weights_only=False)
        net=build_model(torch);net.load_state_dict(ck['model']);net.eval(); predictions={}
        with torch.inference_mode():
            for sid in tracks:
                a=label_arrays[sid]; frames=[]; yy,xx=np.mgrid[0:96,0:128].astype(np.float32);K=a['K']
                for gray in a['gray']:
                    im=np.stack([gray,(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1]],0).astype(np.float32)[None]
                    p=np.exp(net(torch.from_numpy(im)).numpy()[0])
                    frames.append(p)
                predictions[sid]=frames
        per_sample=[]
        for s in samples:
            if s['asset'] not in predictions: continue
            a=label_arrays[s['asset']];j=s['label_frame'];x=s['x128'];y=s['y96'];z=a['z'][j]
            xi=int(np.floor(x+.5));yi=int(np.floor(y+.5)); h,w=z.shape
            if not(0<=xi<w and 0<=yi<h):continue
            # Prediction interpolation follows the exact 64x48 -> 128x96 center mapping.
            ox=np.clip((x+.5)/2-.5,0,63);oy=np.clip((y+.5)/2-.5,0,47)
            p48=predictions[s['asset']][j]
            xa=int(ox);xb=min(xa+1,63);ya=int(oy);yb=min(ya+1,47);dx=ox-xa;dy=oy-ya
            pred=float(p48[ya,xa]*(1-dx)*(1-dy)+p48[ya,xb]*dx*(1-dy)+p48[yb,xa]*(1-dx)*dy+p48[yb,xb]*dx*dy)
            center=bool(a['v'][j,yi,xi] and np.isfinite(z[yi,xi]) and .1<=z[yi,xi]<=100)
            y0=max(0,yi-1);y1=min(h,yi+2);x0=max(0,xi-1);x1=min(w,xi+2)
            valid3=bool(center and a['v'][j,y0:y1,x0:x1].all())
            strict=bool(valid3 and not a['edge'][j,y0:y1,x0:x1].any())
            truth=float(z[yi,xi]) if center else None
            per_sample.append({'center_range':center,'valid3':valid3,'strict_current':strict,'pred_m':pred,'gt_m':truth})
        masks=('center_range','valid3','strict_current')
        scores={}
        for mask in masks:
            rows=[r for r in per_sample if r[mask]]; p=np.array([r['pred_m'] for r in rows]);y=np.array([r['gt_m'] for r in rows])
            scores[mask]={'coverage_count':len(rows),'coverage_fraction_of_all_tracks':len(rows)/max(1,len(per_sample)),
                'abs_rel':float(np.mean(np.abs(p-y)/y)) if len(rows) else None,
                'signed_relative_bias':float(np.mean((p-y)/y)) if len(rows) else None,
                'log_rmse':float(np.sqrt(np.mean(np.log(p/y)**2))) if len(rows) else None}
        model_scores[stage]={'checkpoint_sha256':__import__('hashlib').sha256(ckpath.read_bytes()).hexdigest(),'all_track_count':len(per_sample),'masks':scores}
    def summarize(rows):
        keys=('plane_rms_rel','plane_p90_rel','range_rel','max_adjacent_jump_rel','largest_depth_gap_rel')
        result={'count':len(rows)}
        for k in keys:
            x=np.array([r[k] for r in rows if r[k] is not None],float)
            if len(x):result[k]={'median':float(np.median(x)),'p90':float(np.percentile(x,90)),'n':len(x)}
        return result
    byclass={}
    for c in ('forest','room','warehouse'):
        ar=[(sid,r) for sid,r in all_assets.items() if r['class']==c]
        tr=[s for s in samples if s['class']==c]
        cand=[s for s in tr if s['blocked_by_current_rule']]
        admitted=[s for s in tr if s['center_valid'] and not s['blocked_by_current_rule'] and .1<=s['center_z_m']<=100]
        byclass[c]={'assets':len(ar),'eligible_fraction_before_pool_mean':float(np.mean([r['train_eligible_fraction_before_pool'] for _,r in ar])),
                    'track_samples':len(tr),'blocked_track_samples':len(cand),'admitted_current_rule':len(admitted),
                    'blocked_geometry':summarize(cand),'admitted_geometry':summarize(admitted),
                    'blocked_low_residual_count':sum(s['plane_rms_rel'] is not None and s['plane_rms_rel']<.005 and s['largest_depth_gap_rel']<.02 for s in cand),
                    'blocked_high_structure_count':sum(s['plane_rms_rel'] is not None and (s['plane_rms_rel']>.02 or s['largest_depth_gap_rel']>.05) for s in cand)}
    out={'schema':1,'method':'3D camera-space orthogonal plane fit over valid 5x5 neighborhood around each tracked point; all-valid range stratification; depth gap and adjacent jumps are descriptive heuristics, not visibility truth. Exact source_camera_indices and pixel-center transform from MSCKF comparison pipeline.','inputs':{'manifest':str(MANIFEST),'track_dump':str(TRACKS)},
         'asset_pixel_audit':all_assets,'track_sample_count':len(samples),'track_class_summary':byclass,'model_all_track_scores':model_scores,'track_samples':samples}
    OUT.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'track_count':len(samples),'class_summary':byclass,'asset_edge_fraction':{k:v['edge_fraction_of_valid_inrange'] for k,v in all_assets.items()}},indent=2))
if __name__=='__main__':main()
