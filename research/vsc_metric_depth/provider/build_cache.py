#!/usr/bin/env python3
"""Render exact center rays and run frozen CNN, once per exposure."""
import argparse, hashlib, json, sys, time, subprocess, os
from pathlib import Path
import numpy as np, cv2
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[3]; HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'research/depth_translation_playback'),str(ROOT/'research/stage3_depth_geometry_eval'),'/data/backups/rganapa/Sebastian/gen3/research/i5']
from playback import SensorEpisode,sha
from stage2_adapter import load,predict

def main():
 p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('output',type=Path);p.add_argument('--frames',type=int,default=1200);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');a=p.parse_args()
 if 'test' in str(a.archive).lower(): raise ValueError('TEST data prohibited')
 ep=SensorEpisode(a.archive,a.frames); ck=ROOT/'research/stage2_depth_full/depth_cnn_epoch95.pt'; net,provenance=load(ck)
 a.output.parent.mkdir(parents=True,exist_ok=True)
 temp=a.output.with_suffix('.render.npy');env=os.environ.copy();env.update(CONTA_CACHE='/data/backups/rganapa/Sebastian/gen/conta',HYPERLUX_CACHE_DIR=str(ROOT/'research/stage1_20261128/s1depthbuilds/cache'),CUDAARCHS='90',PATH='/data/backups/rganapa/Sebastian/venv-sim11/bin:'+os.environ.get('PATH',''))
 subprocess.run(['/data/backups/rganapa/Sebastian/venv-sim11/bin/python',str(HERE/'render.py'),str(a.archive),str(temp),str(len(ep.stamps))],env=env,check=True)
 exact=np.load(temp);temp.unlink();scene='resolved by renderer'
 n=len(ep.stamps);cnn=np.zeros_like(exact);start=time.time()
 if a.device=='cuda':
  torch.backends.cudnn.allow_tf32=False
  yy,xx=np.mgrid[:96,:128].astype(np.float32)
  rays=np.stack(((xx-ep.K[0,2])/ep.K[0,0],(yy-ep.K[1,2])/ep.K[1,1])).astype(np.float32)
  net.to('cuda')
 for j in range(0,n,16):
  count=min(16,n-j)
  batch=[]
  for i in range(j,j+count):
   frame=cv2.resize(ep.image(i),(320,240),interpolation=cv2.INTER_AREA)
   if frame.ndim==2:frame=np.repeat(frame[...,None],3,axis=2)
   gray=np.clip(np.floor(cv2.resize(frame.astype(np.float32).mean(axis=2),(128,96),interpolation=cv2.INTER_AREA)+.5),0,255).astype(np.uint8)
   if a.device=='cpu':
    cnn[i]=predict(net,gray,ep.K)
   else:
    batch.append(np.concatenate((gray[None].astype(np.float32)/255.,rays)))
  if batch:
   with torch.inference_mode():
    z=net(torch.from_numpy(np.stack(batch)).to('cuda')).exp()
    cnn[j:j+count]=F.interpolate(z[:,None],size=(96,128),mode='bilinear',align_corners=False)[:,0].cpu().numpy()
  print(f'{ep.name} {j+count}/{n}',flush=True)
 exact[~np.isfinite(exact)|(exact<=0)]=0;cnn[~np.isfinite(cnn)|(cnn<=0)]=0
 a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp.npz');np.savez_compressed(tmp,timestamps_ns=ep.stamps,exact=exact,cnn=cnn,K=ep.K);tmp.replace(a.output)
 manifest={'episode':ep.name,'frames':n,'archive':str(a.archive),'archive_sha256':sha(a.archive),'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'checkpoint_provenance':provenance,'cache_sha256':sha(a.output),'scene':str(scene),'timestamp':'camera CSV integer ns relative to episode origin','depth':'mid-exposure sharp optical-axis meters; zero invalid','image_preprocess':'320x240 area RGB mean, 128x96 area, half-up uint8','elapsed_s':time.time()-start,'selection':'local validation, previously used for model selection'}
 manifest['inference_device']=a.device
 a.output.with_suffix('.json').write_text(json.dumps(manifest,indent=2,default=str)+'\n')
if __name__=='__main__':main()
