#!/usr/bin/env python3
"""Local diagnostic: isolate metric scale versus depth shape on held-out assets.

Per-frame GT scale alignment is an oracle diagnostic, never inference. Zeroing
images is an out-of-distribution perturbation, not a trained input ablation.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import training as tr

HERE=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,default=HERE/'config.json')
    ap.add_argument('--stage',choices=tr.STAGES,default='bootstrap');a=ap.parse_args()
    c,_=tr.config_load(a.config);d=tr.read_manifest(c,a.stage);torch.set_num_threads(1)
    checkpoint=Path(c['output_dir'])/'artifacts'/a.stage/'checkpoint_best.pt'
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if ck['manifest_sha256']!=d['manifest_sha256']:raise RuntimeError('checkpoint/manifest mismatch')
    model=tr.build_model(torch,c['width'],c['min_depth_m'],c['max_depth_m']);model.load_state_dict(ck['model']);model.eval()
    store=tr.ShardStore(2);rows=[]
    with torch.no_grad():
        for fi,rec in enumerate(d['val']):
            raw=store.get(rec);n=len(raw['gray']);pred=[];zero=[]
            for j in range(0,n,4):
                refs=np.array([(fi,k) for k in range(j,min(n,j+4))],np.int64)
                im,_,_=tr.make_batch(torch,store,d['val'],refs,'cpu',c)
                for dest,inp in [(pred,im),(zero,torch.cat((torch.zeros_like(im[:,:1]),im[:,1:]),1))]:
                    z=torch.exp(model(inp))[:,None]
                    dest.append(torch.nn.functional.interpolate(z,(96,128),mode='bilinear',align_corners=False)[:,0].numpy())
            p=np.concatenate(pred);p0=np.concatenate(zero);gt=raw['depth_m'].astype(np.float32)
            valid=raw['valid'].astype(bool)&np.isfinite(gt)&(gt>=c['min_depth_for_loss_m'])&(gt<=c['max_depth_for_loss_m'])
            frames=[]
            for j in range(n):
                mask=valid[j]
                if not mask.any():continue
                x=p[j][mask];y=gt[j][mask];z=p0[j][mask]
                # Log least-squares optimum for one multiplicative scalar per image.
                factor=float(np.exp(np.mean(np.log(y)-np.log(x))))
                ratios=y/x;weights=x/y;order=np.argsort(ratios);cum=np.cumsum(weights[order]);opt=float(ratios[order[min(np.searchsorted(cum,cum[-1]/2),len(order)-1)]])
                frames.append({'frame':j,'raw_abs_rel':float(np.mean(np.abs(x-y)/y)),
                    'oracle_log_scale_aligned_abs_rel':float(np.mean(np.abs(factor*x-y)/y)),
                    'oracle_absrel_optimal_scale_aligned_abs_rel':float(np.mean(np.abs(opt*x-y)/y)),
                    'oracle_log_scale_multiplier':factor,'oracle_absrel_optimal_scale_multiplier':opt,'zero_image_abs_rel':float(np.mean(np.abs(z-y)/y)),
                    'zero_image_prediction_relative_change':float(np.mean(np.abs(z-x)/np.maximum(x,0.1)))})
            fields=('raw_abs_rel','oracle_log_scale_aligned_abs_rel','oracle_absrel_optimal_scale_aligned_abs_rel','zero_image_abs_rel','zero_image_prediction_relative_change')
            rows.append({'id':rec['id'],'class':rec['setting_class'],'asset_key':rec['asset_key'],
                **{k:float(np.mean([f[k] for f in frames])) for k in fields},'frames':frames})
    fields=('raw_abs_rel','oracle_log_scale_aligned_abs_rel','oracle_absrel_optimal_scale_aligned_abs_rel','zero_image_abs_rel','zero_image_prediction_relative_change')
    result={'stage':a.stage,'status':'complete','checkpoint_sha256':tr.sha256(checkpoint),
        'manifest_sha256':d['manifest_sha256'],'test745_opened':False,'scale_alignment_is_GT_oracle':True,
        'image_perturbation_is_OOD_not_trained_ablation':True,'evaluation_pixels':'all valid in-range optical Z, including marked edges',
        'macro_over_eight_validation_assets':{k:float(np.mean([r[k] for r in rows])) for k in fields},
        'per_class':{cl:{k:float(np.mean([r[k] for r in rows if r['class']==cl])) for k in fields}
                     for cl in sorted({r['class'] for r in rows})},'per_flight':rows}
    out=Path(c['output_dir'])/'artifacts'/a.stage/'scale_diagnostic.json';tr.atomic_json(out,result)
    print(json.dumps({k:result[k] for k in ['stage','macro_over_eight_validation_assets','per_class']},indent=2))

if __name__=='__main__':main()
