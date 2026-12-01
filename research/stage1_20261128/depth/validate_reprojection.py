import glob, json, os
import numpy as np
out={}
for path in sorted(glob.glob(os.path.join(os.path.dirname(__file__), 'out/s3v3va-*.npz'))):
 z=np.load(path); d=z['depth'].astype(float); valid=z['valid']; K=z['K']; inv=np.linalg.inv(K); Ts=z['T_wc']; n,h,w=d.shape
 pairs=[]
 for k in range(n-1):
  yy,xx=np.mgrid[:h,:w]; pix=np.stack((xx.ravel(),yy.ravel(),np.ones(h*w)),axis=1); dep=d[k].ravel(); m=valid[k].ravel() & np.isfinite(dep) & (dep>0)
  Xc=(pix @ inv.T)*dep[:,None]; Xw=Xc @ Ts[k,:3,:3].T + Ts[k,:3,3]; Xj=(Xw-Ts[k+1,:3,3]) @ Ts[k+1,:3,:3]
  q=Xj @ K.T; u=q[:,0]/q[:,2]; v=q[:,1]/q[:,2]; inside=m & (Xj[:,2]>0) & (u>=0)&(u<w-1)&(v>=0)&(v<h-1)
  idx=np.flatnonzero(inside); ui=np.rint(u[idx]).astype(int); vi=np.rint(v[idx]).astype(int); td=d[k+1,vi,ui]; tv=valid[k+1,vi,ui] & np.isfinite(td)&(td>0)
  # target depth at projected pixel is compared against projected optical-axis z; visible points should agree up to raster and float16 quantization.
  delta=np.abs(td-Xj[idx,2]); tol=np.maximum(.03,.01*Xj[idx,2]); agree=tv & (delta<=tol)
  pairs.append({'source_valid':int(m.sum()),'projected_in_frame':int(inside.sum()),'target_valid':int(tv.sum()),'visible_depth_agree':int(agree.sum()),'agree_fraction_of_target_valid':float(agree.sum()/max(tv.sum(),1)),'median_abs_z_delta_m':float(np.median(delta[tv])) if tv.any() else None,'median_camera_translation_m':float(np.linalg.norm(Ts[k+1,:3,3]-Ts[k,:3,3]))})
 out[os.path.basename(path)]=pairs
 print(os.path.basename(path), 'pairs',len(pairs),'aggregate',sum(p['visible_depth_agree'] for p in pairs),sum(p['target_valid'] for p in pairs), 'median pair agree',np.median([p['agree_fraction_of_target_valid'] for p in pairs if p['target_valid']]))
json.dump(out,open(os.path.join(os.path.dirname(__file__),'reprojection_validation.json'),'w'),indent=2)
