#!/usr/bin/env python3
"""Independent full-raster depth evaluation, including discontinuity pixels.

Training excludes marked boundaries. These held-out metrics additionally score
all valid pixels so that easy interior-only accuracy is never a dense claim.
The optional watcher needs no agent tokens and never acquires a GPU.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import training as tr

HERE=Path(__file__).resolve().parent

def evaluate(config,stage):
    c,_=tr.config_load(config);d=tr.read_manifest(c,stage)
    root=Path(c['output_dir']);cp=root/'artifacts'/stage/'checkpoint_best.pt'
    ck=torch.load(cp,map_location='cpu',weights_only=False)
    if ck['manifest_sha256']!=d['manifest_sha256']:raise RuntimeError('checkpoint/manifest mismatch')
    torch.set_num_threads(1)
    model=tr.build_model(torch,int(c['width']),float(c['min_depth_m']),float(c['max_depth_m']))
    model.load_state_dict(ck['model']);model.eval();store=tr.ShardStore(2);per=[]
    with torch.no_grad():
        for fi,rec in enumerate(d['val']):
            a=store.get(rec);n=len(a['gray']);pred=[]
            for j in range(0,n,4):
                refs=np.array([(fi,k) for k in range(j,min(n,j+4))],dtype=np.int64)
                im,_,_=tr.make_batch(torch,store,d['val'],refs,'cpu',c)
                z=torch.exp(model(im))[:,None]
                pred.append(torch.nn.functional.interpolate(z,size=(96,128),mode='bilinear',align_corners=False)[:,0].numpy())
            p=np.concatenate(pred);y=np.asarray(a['depth_m'],dtype=np.float32)
            mask=np.asarray(a['valid'],bool)&np.isfinite(y)&(y>=c['min_depth_for_loss_m'])&(y<=c['max_depth_for_loss_m'])
            edge=np.asarray(a['edge'],bool)
            row={'id':rec['id'],'class':rec['setting_class'],'asset_key':rec['asset_key'],
                 'frames':n,'total_pixels':int(y.size),'valid_in_range_pixels':int(mask.sum()),
                 'marked_edge_fraction_of_valid':float((mask&edge).sum()/max(mask.sum(),1))}
            for name,m in [('all_valid',mask),('interior',mask&~edge),('marked_edges',mask&edge)]:
                row[name]=tr.metric_summary(p,y,m) if m.any() else None
            per.append(row)
    summary={}
    for group in ('all_valid','interior','marked_edges'):
        use=[r[group] for r in per if r[group] is not None]
        fields=('abs_rel','rmse_m','log_rmse','signed_relative_bias','geometric_scale_bias')
        summary[group]={k:float(np.mean([r[k] for r in use])) for k in fields}
    result={'stage':stage,'status':'complete','checkpoint_sha256':tr.sha256(cp),
       'manifest_sha256':d['manifest_sha256'],'evaluation_source_sha256':tr.sha256(Path(__file__)),
       'model_selected_on':'training-side interior masked validation AbsRel; these additional metrics are diagnostic',
       'output_resize':'64x48 metric-Z bilinear interpolation to128x96; align_corners=false',
       'scale_alignment':'none','depth_range_m':[c['min_depth_for_loss_m'],c['max_depth_for_loss_m']],
       'validation_assets':len(d['val_asset_keys']),'asset_disjoint':True,'test745_opened':False,
       'macro_over_fixed_eight_assets':summary,'per_flight':per}
    tr.atomic_json(root/'artifacts'/stage/'dense_validation.json',result)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=HERE/'config.json')
    p.add_argument('--stage',choices=tr.STAGES);p.add_argument('--watch',action='store_true');a=p.parse_args()
    if not a.watch:
        if a.stage is None:p.error('--stage or --watch is required')
        print(json.dumps(evaluate(a.config,a.stage)['macro_over_fixed_eight_assets'],indent=2));return
    cfg=json.loads(a.config.read_text());root=Path(cfg['output_dir']);completed=set();failures={}
    while len(completed)<3:
        if (root/'STOP').exists():return
        for stage in tr.STAGES:
            if stage in completed:continue
            sp=root/'artifacts'/stage/'training_status.json'
            if not sp.is_file() or json.loads(sp.read_text()).get('status')!='complete':continue
            try:
                evaluate(a.config,stage);completed.add(stage)
                print(json.dumps({'stage':stage,'dense_validation':'complete'}),flush=True)
            except Exception as e:
                failures[stage]=failures.get(stage,0)+1
                tr.atomic_json(root/'dense_evaluation_status.json',{'status':'retry_wait','error':repr(e),'failures':failures})
                if failures[stage]>=3:raise
        tr.atomic_json(root/'dense_evaluation_status.json',{'status':'complete' if len(completed)==3 else 'waiting',
            'completed_stages':sorted(completed),'test745_opened':False})
        if len(completed)<3:time.sleep(60)

if __name__=='__main__':main()
