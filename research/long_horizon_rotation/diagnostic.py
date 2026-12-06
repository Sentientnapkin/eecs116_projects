#!/usr/bin/env python3
"""Offline matched-pair rotation diagnostic; images through endpoint only.
Run after orientation_measurement_audit/analyze.py using the viobench Python.
"""
import csv,json,zipfile,io,os,re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2

H=Path(__file__).resolve().parent
ROOT=H.parent
POOL=Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/strong/pools')
RBC=np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
cv2.setNumThreads(1)
def mat(row,key):return np.array([float(row[f'{key}_R{i}']) for i in range(9)]).reshape(3,3)
def rv(M):return cv2.Rodrigues(M)[0].ravel()
def errors(M,Z,G):
 v=rv(Z.T@M); g=G.T@np.array([0.,0.,1.]); y=v@g
 return [float(np.degrees(np.linalg.norm(v))),float(np.degrees(np.linalg.norm(v-y*g))),float(np.degrees(abs(y)))]
def calc_visual(f0,f1,pred,K):
 kp0,d0=f0;kp1,d1=f1
 if d0 is None or d1 is None:return None,'no_descriptors',0,0,0
 mm=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d0,d1,k=2)
 mm=[m for v in mm if len(v)==2 for m,n in [v] if m.distance<0.75*n.distance]
 if len(mm)<20:return None,'few_matches',len(mm),0,0
 p0=np.array([kp0[m.queryIdx].pt for m in mm]);p1=np.array([kp1[m.trainIdx].pt for m in mm])
 try: E,mask=cv2.findEssentialMat(p0,p1,K,method=cv2.RANSAC,prob=0.999,threshold=1.0,maxIters=2000)
 except cv2.error:return None,'essential_exception',len(mm),0,0
 if E is None:return None,'essential_failed',len(mm),0,0
 # Essential maps first camera rays into second; camera pose pair is transpose.
 candidates=[]
 for i in range(0,E.shape[0],3):
  e=E[i:i+3];r1,r2,_=cv2.decomposeEssentialMat(e)
  for r in (r1,r2):
   body=RBC@r.T@RBC.T
   candidates.append((np.linalg.norm(rv(pred.T@body)),body))
 dist,rot=min(candidates,key=lambda x:x[0]);n=int(mask.sum());ratio=n/len(mm)
 # Confidence excludes oracle; selection uses only current gyro prediction.
 if n<20 or ratio<0.4 or dist>np.deg2rad(10):return None,'low_confidence',len(mm),n,float(np.degrees(dist))
 return rot,'ok',len(mm),n,float(np.degrees(dist))
def run(item):
 co,ep,rows=item;cv2.setNumThreads(1); cv2.setRNGSeed(123)
 rows={int(r['k']):r for r in rows}; times=list(range(20,1191,20))
 with zipfile.ZipFile(POOL/co/(ep+'.zip')) as z:
  calibration=z.read(ep+'/mav0/cam0/sensor.yaml').decode()
  intrinsics=[float(x) for x in re.search(r'intrinsics:\s*\n((?:- [^\n]+\n){4})',calibration).group(1).replace('- ','').split()]
  fx,fy,cx,cy=intrinsics;K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
  csvlines=z.read(ep+'/mav0/cam0/data.csv').decode().splitlines()
  imagefiles=[line.split(',')[1].strip() for line in csvlines if line and not line.startswith('#')]
  orb=cv2.ORB_create(nfeatures=3000,scaleFactor=1.2,nlevels=8,edgeThreshold=19,fastThreshold=10)
  features={}
  for k in times:
   im=cv2.imdecode(np.frombuffer(z.read(ep+'/mav0/cam0/data/'+imagefiles[k]),np.uint8),cv2.IMREAD_GRAYSCALE)
   features[k]=orb.detectAndCompute(im,None)
 out=[]
 for end in times:
  for sec in (1,2,5,10):
   start=end-20*sec
   if start not in features:continue
   gt0=mat(rows[start],'gt_abs');gt1=mat(rows[end],'gt_abs');Z=gt0.T@gt1
   gyro=np.eye(3)
   for k in range(start+10,end+1,10):gyro=gyro@mat(rows[k],'gyro')
   traj=mat(rows[start],'current').T@mat(rows[end],'current')
   visual,status,matches,inliers,diff=calc_visual(features[start],features[end],gyro,K)
   d=dict(cohort=co,episode=ep,start=start,end=end,seconds=sec,status=status,matches=matches,inliers=inliers,gyro_visual_deg=diff)
   for name,M in [('gyro',gyro),('trajectory',traj),('visual',visual)]:
    if M is not None:
     for key,val in zip(('total','tilt','yaw'),errors(M,Z,gt1)):d[name+'_'+key]=val
     for j,v in enumerate(M.flat):d[name+'_R'+str(j)]=float(v)
   out.append(d)
 return out
if __name__=='__main__':
 os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
 rows=list(csv.DictReader((ROOT/'orientation_measurement_audit/pairs.csv').open()))
 manifest=json.loads((ROOT/'orientation_measurement_audit/manifest.json').read_text())
 items=[(co,ep,[r for r in rows if r['episode']==ep]) for co,ep in manifest['episodes']]
 with ProcessPoolExecutor(max_workers=4) as pool: result=sum(pool.map(run,items),[])
 keys=sorted(set().union(*(x.keys() for x in result)))
 with (H/'pairs.csv').open('w') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows(result)
 print('wrote',len(result),'pairs',flush=True)
