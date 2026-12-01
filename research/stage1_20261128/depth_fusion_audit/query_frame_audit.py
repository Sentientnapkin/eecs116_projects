#!/usr/bin/env python3
"""Compare guest-native and incorrectly halved depth lookup pixels on warehouse traces."""
import sys, json, zipfile
from pathlib import Path
import numpy as np
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
sys.path.insert(0,str(ROOT))
from research.stage1_20261128.dense_depth.query_dense_depth import query as query_half
def query_native(depth, valid, u, v):
 h,w=valid.shape
 if not np.isfinite(u+v) or u<0 or v<0 or u>=w-1 or v>=h-1:return None,'bounds'
 x,y=int(np.floor(u)),int(np.floor(v));p=depth[y:y+2,x:x+2].astype(np.float64);m=valid[y:y+2,x:x+2]
 if not bool(m.all()) or not bool(np.isfinite(p).all()) or bool((p<=0).any()):return None,'invalid'
 med=float(np.median(p));spread=float(p.max()-p.min())
 if spread>max(.03,.01*med):return None,'discontinuity'
 a,b=u-x,v-y;z=(1-a)*(1-b)*p[0,0]+a*(1-b)*p[0,1]+(1-a)*b*p[1,0]+a*b*p[1,1]
 return float(z),'hit'
EP='s3v3va-wa-9300300'
ZIP=Path('/data/backups/rganapa/Sebastian/gen3/out/keep')/(EP+'.zip')
NPZ=ROOT/'research/stage1_20261128/depth/out'/(EP+'_depth320.npz')
TRACE0=ROOT/'research/stage1_20261128/depth/track_depth_trace.txt'
TRACE1=ROOT/'research/stage1_20261128/depth/measurement_runs/finite10-07af9f54'/EP/'report/logs/dc7e1f94d9607a595e7d8468dab5ea0eeaae273b/stderr.txt'
with zipfile.ZipFile(ZIP) as z:
    meta=json.loads(z.read(EP+'/episode.json'))
with np.load(NPZ) as z:
    dep=z['depth']; valid=z['valid']; K=z['K'] if 'K' in z else None
# Episode source config is 640x480; viobench Episode.guest_config scales intrinsics to requested resolution using center preserving pixel map.
cam=meta['config']['camera']; intr0=[cam['fx'],cam['fy'],cam['cx'],cam['cy']]
sx=320/meta['config']['image']['width']; sy=240/meta['config']['image']['height']
intr320=[intr0[0]*sx,intr0[1]*sy,(intr0[2]+.5)*sx-.5,(intr0[3]+.5)*sy-.5]
counts={'baseline':{'native_hit':0,'native_miss':0,'half_hit':0,'half_miss':0},'changed':{'native_hit':0,'native_miss':0,'half_hit':0,'half_miss':0}}
errs={'baseline':[],'changed':[]}; resid={'baseline':[],'changed':[]}; ncoords=[]
for name,path in [('baseline',TRACE0),('changed',TRACE1)]:
  for line in path.read_text(errors='replace').splitlines():
    t=line.split()
    if len(t)<8 or t[0]!='DTR': continue
    try: f=int(t[1]); u=float(t[5]); v=float(t[6])
    except: continue
    if not (0<=f<len(dep)): continue
    if len(ncoords)<10000: ncoords.append([u,v])
    zpred=float(t[7])
    a,_=query_native(dep[f],valid[f],u,v)
    b,_=query_native(dep[f],valid[f],(u+.5)*.5-.5,(v+.5)*.5-.5)
    for label,z in [('native',a),('half',b)]:
      counts[name][label+('_hit' if z is not None else '_miss')]+=1
    if a is not None and b is not None: errs[name].append(abs(a-b))
    if a is not None: resid[name].append(a-zpred)
result={'episode':EP,'source_image_size':[meta['config']['image']['width'],meta['config']['image']['height']],
 'guest_resolution':[320,240],'guest_frame_width_export':320,'source_intrinsics_fx_fy_cx_cy':intr0,
 'independently_scaled_guest_intrinsics_fx_fy_cx_cy':intr320,'renderer_depth_K':[[178.9075429943045,0,159.5],[0,178.9075429943045,119.5],[0,0,1]],
 'transformation':{'loader_source':'viobench/tools/datasets/episode.py guest_config(resolution) scales intrinsics and pixel centers before init','runtime_source':'feature_rows emits u=fx*o.x+cx; o.x=(pixel-cx)/fx; frame_width()=320; IMG_W=320','depth_map':'320x240 at renderer K'},
 'query_counts':counts,'trace_observations':{k:v['native_hit']+v['native_miss'] for k,v in counts.items()},
 'shared_hit_depth_diff_abs_median':{k:float(np.median(v)) if v else None for k,v in errs.items()},
 'pre_update_native_query_minus_filter_triangulated_Z_m':{k:{'count':len(v),'median':float(np.median(v)) if v else None,'median_abs':float(np.median(np.abs(v))) if v else None,'p90_abs':float(np.quantile(np.abs(v),.9)) if v else None} for k,v in resid.items()},
 'first_native_coordinates_sample':ncoords[:10],
 'conclusion':'u=fx*o.x+cx is already in guest-native 320x240 pixels; applying the pixel-center 640-to-320 transform again halves an already resized coordinate.'}
out=ROOT/'research/stage1_20261128/depth_fusion_audit/frame_query_audit.json'; out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
