import csv, json, numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent; trace=D/'track_depth_trace.txt'; z=np.load(D/'out/s3v3va-wa-9300300_depth320.npz'); dep=z['depth'].astype(np.float32); valid=z['valid']; H,W=dep.shape[1:]
rows=[]
for line in trace.read_text().splitlines():
 if not line.startswith('DTR '): continue
 _,fr,cur,tid,k,u,v,ztri=line.split(); fr=int(fr);cur=int(cur);tid=int(tid);k=int(k);u=float(u);v=float(v);ztri=float(ztri)
 # estimator coordinates are in the 640x480 image; resize uses OpenCV pixel-center mapping.
 x=(u+.5)*.5-.5; y=(v+.5)*.5-.5; xi=int(np.rint(x)); yi=int(np.rint(y)); inb=0<=fr<len(dep) and 0<=xi<W and 0<=yi<H
 if not inb: rows.append([fr,cur,tid,k,u,v,x,y,'','', '',ztri,'']); continue
 ok=bool(valid[fr,yi,xi] and np.isfinite(dep[fr,yi,xi]) and dep[fr,yi,xi]>0); d=float(dep[fr,yi,xi]) if ok else float('nan')
 x0=int(np.floor(x)); y0=int(np.floor(y)); xs=[max(0,min(W-1,x0)),max(0,min(W-1,x0+1))]; ys=[max(0,min(H-1,y0)),max(0,min(H-1,y0+1))]
 vals=dep[fr][np.ix_(ys,xs)]; m=valid[fr][np.ix_(ys,xs)]&np.isfinite(vals)&(vals>0); spread=float(vals[m].max()-vals[m].min()) if m.any() else float('nan'); smooth=bool(m.all() and spread<=max(.03,.01*d)) if ok else False
 # Bilinear interpolation only for fully valid, locally smooth 2x2 neighborhoods; keep nearest sample as raw observation.
 if smooth:
  ax=x-x0; ay=y-y0; db=(1-ay)*((1-ax)*vals[0,0]+ax*vals[0,1])+ay*((1-ax)*vals[1,0]+ax*vals[1,1])
 else: db=float('nan')
 rows.append([fr,cur,tid,k,u,v,x,y,d if ok else '',int(ok),spread if np.isfinite(spread) else '',ztri,(d-ztri) if ok else '',db if smooth else '',int(smooth)])
out=D/'track_depth_samples.csv'
with out.open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['observation_frame','update_frame','track_slot','observation_slot','u_640','v_480','u_320','v_240','nearest_depth_z_m','depth_valid','neighbor_spread_m','triangulated_z_from_filter_pose_m','depth_minus_triangulated_z_m','smooth_bilinear_depth_z_m','smooth_depth_gate']);w.writerows(rows)
valid_rows=[r for r in rows if r[9]==1]; smooth_rows=[r for r in rows if r[14]==1];
vals=np.array([float(r[8]) for r in valid_rows]); spreads=np.array([float(r[10]) for r in valid_rows]);resid=np.array([float(r[12]) for r in valid_rows]); ztri=np.array([float(r[11]) for r in valid_rows]);
summary={'episode':'s3v3va-wa-9300300','depth_path':str(D/'out/s3v3va-wa-9300300_depth320.npz'),'trace_rows':len(rows),'rows_with_valid_nearest_depth':len(valid_rows),'valid_fraction_at_actual_MSCKF_observation_pixels':len(valid_rows)/max(len(rows),1),'rows_with_smooth_bilinear_neighborhood':len(smooth_rows),'smooth_gate_fraction':len(smooth_rows)/max(len(valid_rows),1),'nearest_depth_z_m_quantiles':np.quantile(vals,[0,.1,.5,.9,1]).tolist() if len(vals) else [],'neighbor_spread_m_quantiles':np.quantile(spreads,[0,.5,.9,.99,1]).tolist() if len(spreads) else [],'filter_triangulation_z_residual_m_quantiles':np.quantile(resid,[0,.1,.5,.9,.99,1]).tolist() if len(resid) else [],'frame_index_range':[min(int(r[0]) for r in rows),max(int(r[0]) for r in rows)],'distinct_observation_frames':len(set(int(r[0]) for r in rows)),'distinct_update_frames':len(set(int(r[1]) for r in rows)),'distinct_track_slots':len(set(int(r[2]) for r in rows)),'pixel_mapping':'640x480 to 320x240 with center mapping (u+0.5)*0.5-0.5; nearest pixel sample, bilinear emitted only with four valid neighbours and spread <= max(3 cm, 1% z)','uses_GT_correspondences':False}
(D/'track_depth_join_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
