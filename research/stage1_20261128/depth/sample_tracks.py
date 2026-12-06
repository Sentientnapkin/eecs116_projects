import glob,os,json,cv2,numpy as np
cv2.setNumThreads(1); res={}
for path in sorted(glob.glob(os.path.join(os.path.dirname(__file__),'out/s3v3va-*.npz'))):
 z=np.load(path); rgb=z['rgb']; d=z['depth'].astype('float32'); valid=z['valid']; pair=[]
 for t in range(len(rgb)-1):
  g0=cv2.cvtColor(rgb[t],cv2.COLOR_RGB2GRAY); g1=cv2.cvtColor(rgb[t+1],cv2.COLOR_RGB2GRAY)
  pts=cv2.goodFeaturesToTrack(g0,maxCorners=250,qualityLevel=.01,minDistance=5,blockSize=5)
  if pts is None: continue
  nxt,st,err=cv2.calcOpticalFlowPyrLK(g0,g1,pts,None,winSize=(21,21),maxLevel=3)
  p=pts[st.ravel()==1,0]; q=nxt[st.ravel()==1,0]; inside=(p[:,0]>=0)&(p[:,0]<160)&(p[:,1]>=0)&(p[:,1]<120); p=p[inside];q=q[inside]
  xi=np.rint(p[:,0]).astype(int); yi=np.rint(p[:,1]).astype(int); good=valid[t,yi,xi] & np.isfinite(d[t,yi,xi])
  xj=np.rint(q[:,0]).astype(int); yj=np.rint(q[:,1]).astype(int); in2=(xj>=0)&(xj<160)&(yj>=0)&(yj<120); good2=good & in2
  target=valid[t+1,np.clip(yj,0,119),np.clip(xj,0,159)]
  pair.append({'tracks':len(p),'source_depth_valid':int(good.sum()),'source_valid_fraction':float(good.mean()) if len(good) else None,'target_depth_valid':int((good2&target).sum()),'depth_median_m':float(np.median(d[t,yi[good],xi[good]])) if good.any() else None})
 res[os.path.basename(path)]={'frames':len(rgb),'tracked_pairs':len(pair),'tracks_total':sum(x['tracks'] for x in pair),'source_depth_samples':sum(x['source_depth_valid'] for x in pair),'target_depth_samples':sum(x['target_depth_valid'] for x in pair),'median_pair_valid_fraction':float(np.median([x['source_valid_fraction'] for x in pair if x['source_valid_fraction'] is not None])) if pair else None}
json.dump(res,open(os.path.join(os.path.dirname(__file__),'tracked_pixel_sampling.json'),'w'),indent=2); print(json.dumps(res,indent=2))
