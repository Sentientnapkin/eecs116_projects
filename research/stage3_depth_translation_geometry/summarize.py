#!/usr/bin/env python3
"""Build scene, depth, exposure, and measured-trackability coverage summaries."""
import json, zipfile
from pathlib import Path
import numpy as np
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
OUT=ROOT/'research/stage3_depth_translation_geometry'
DEP=ROOT/'research/stage2_depth_data/out'
META=ROOT/'research/stage2_depth_full/metadata/val'
ARMS=('gt_depth_gt_rotation','gt_depth_gyro_rotation','learned_depth_gt_rotation','learned_depth_gyro_rotation')
CLASSES={'fo':'forest','ro':'room','wa':'warehouse'}

def agg(rows,group_name):
 o={'group':group_name,'attempted':len(rows),'arms':{}}
 for arm in ARMS:
  rs=[w['arms'][arm] for w in rows];ok=[r for r in rs if r.get('status')=='ok']
  d={'success':len(ok),'coverage':len(ok)/max(len(rs),1),'failure_status_counts':{}}
  for r in rs:
   if r.get('status')!='ok':d['failure_status_counts'][r.get('status','missing')]=d['failure_status_counts'].get(r.get('status','missing'),0)+1
  for key in ('endpoint_norm_error_m','direction_error_deg','speed_equiv_error_mps'):
   vals=[r[key] for r in ok if key in r]
   d[key]={'median':float(np.median(vals)) if vals else None,'mean':float(np.mean(vals)) if vals else None}
  o['arms'][arm]=d
 return o

def main():
 result=json.loads((OUT/'results.json').read_text()); windows=result['windows']; byid={}
 depmedian={};exposure={}
 for w in windows:
  eid=w['id']
  if eid not in depmedian:
   a=np.load(DEP/(eid+'.npz'),allow_pickle=False);z=a['depth'].astype(np.float32);m=a['valid'].astype(bool)&~a['edge'].astype(bool)&np.isfinite(z)&(z>0.1)&(z<100)
   depmedian[eid]=np.nanmedian(np.where(m,z,np.nan),axis=(1,2))
   with zipfile.ZipFile(META/(eid+'.metadata.zip')) as q:ep=json.loads(q.read(eid+'/episode.json'))
   exposure[eid]=float(ep['meta'].get('exposure_sampled_s',ep['meta']['flight']['exposure_s']))
  ci=w['label_index']; zmed=float(depmedian[eid][ci]); w['dense_gt_median_depth_m']=zmed
  w['sampled_exposure_s']=exposure[eid]
  w['setting_class']=CLASSES[eid.split('-')[1][:2]]
  w['exposure_blur_proxy_bin']='short_<=10ms' if exposure[eid]<=.01 else ('medium_10_to_40ms' if exposure[eid]<=.04 else 'long_>40ms')
  count=int(w['frontend'].get('fb',0));w['lk_trackability_bin']='low_<=10' if count<=10 else ('medium_11_to_40' if count<=40 else 'high_>40')
  w['dense_depth_bin']='near_<5m' if zmed<5 else ('mid_5_to_15m' if zmed<15 else 'far_>=15m')
 byid={eid:[w for w in windows if w['id']==eid] for eid in sorted({w['id'] for w in windows})}
 summary={'status':'complete','n_windows':len(windows),'depth_stratum':'median valid non-edge optical-axis depth across labeled 128x96 frame; bins <5m, 5-15m, >=15m',
  'blur_stratum':'sampled exposure duration from episode metadata; exposure proxy only (not a direct blur measurement)',
  'trackability_stratum':'retained forward-backward-checked LK count; observed feature-track proxy',
  'by_flight':{},'by_depth_bin':{},'by_exposure_blur_proxy':{},'by_lk_trackability':{},'overall':agg(windows,'all')}
 for eid,rs in byid.items():summary['by_flight'][eid]=agg(rs,CLASSES[eid.split('-')[1][:2]])
 for field,dest in [('dense_depth_bin','by_depth_bin'),('exposure_blur_proxy_bin','by_exposure_blur_proxy'),('lk_trackability_bin','by_lk_trackability')]:
  for key in sorted({w[field] for w in windows}):summary[dest][key]=agg([w for w in windows if w[field]==key],key)
 (OUT/'stratified_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'by_flight':{k:{a:{'coverage':v['coverage'],'median_m':v['endpoint_norm_error_m']['median']} for a,v in x['arms'].items()} for k,x in summary['by_flight'].items()},'depth_bins':list(summary['by_depth_bin']),'exposure_bins':list(summary['by_exposure_blur_proxy']),'track_bins':list(summary['by_lk_trackability'])},indent=2))
if __name__=='__main__':main()
