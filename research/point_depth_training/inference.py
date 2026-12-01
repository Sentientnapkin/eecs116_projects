"""Opt-in persistent point-query inference; CPU PyTorch, not a WASM export."""
from pathlib import Path
import numpy as np,torch
import torch.nn as nn,torch.nn.functional as F
from backbone import build_model
HERE=Path(__file__).resolve().parent
class ExpandedPoint(nn.Module):
 def __init__(self):
  super().__init__();self.backbone=build_model(torch,16,.1,100.);self.head=nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
 def forward(self,x,xy):
  grid=xy.clone();grid[:,:,0]=(grid[:,:,0]+.5)*2/128-1;grid[:,:,1]=(grid[:,:,1]+.5)*2/96-1;grid=grid[:,None,:,:];dense=F.interpolate(torch.exp(self.backbone(x))[:,None],size=(96,128),mode='bilinear',align_corners=False);z=F.grid_sample(dense,grid,mode='bilinear',align_corners=False,padding_mode='border')[:,0,0,:].clamp_min(.1);local=F.grid_sample(x,grid,mode='bilinear',align_corners=False,padding_mode='border')[:,:,0,:].transpose(1,2);base=z.log();return (base+.5*torch.tanh(self.head(torch.cat((local,base[:,:,None]),dim=2))[:,:,0])).clamp(np.log(.1),np.log(100.))
class CompactPoint(nn.Module):
 def __init__(self):
  super().__init__();self.encoder=nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,12,3,stride=2,padding=1),nn.SiLU(),nn.Conv2d(12,16,3,stride=2,padding=1),nn.SiLU(),nn.Conv2d(16,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU());self.head=nn.Sequential(nn.Linear(27,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
 def forward(self,x,xy):
  f=self.encoder(F.avg_pool2d(x,2));grid=xy.clone();grid[:,:,0]=(grid[:,:,0]+.5)*2/128-1;grid[:,:,1]=(grid[:,:,1]+.5)*2/96-1;grid=grid[:,None,:,:];feat=F.grid_sample(f,grid,mode='bilinear',align_corners=False,padding_mode='border')[:,:,0,:].transpose(1,2);local=F.grid_sample(x,grid,mode='bilinear',align_corners=False,padding_mode='border')[:,:,0,:].transpose(1,2);return np.log(.1)+(np.log(100)-np.log(.1))*torch.sigmoid(self.head(torch.cat((feat,local),dim=2))[:,:,0])
class PointDepth:
 def __init__(self,kind='compact',checkpoint=None):
  if kind not in ('compact','expanded'):raise ValueError('kind must be compact or expanded')
  self.model=CompactPoint() if kind=='compact' else ExpandedPoint();path=Path(checkpoint) if checkpoint else HERE/('artifacts_compact' if kind=='compact' else 'artifacts')/'best.pt';self.checkpoint=torch.load(path,map_location='cpu',weights_only=False);self.model.load_state_dict(self.checkpoint['model']);self.model.eval()
 def predict(self,gray,K,xy):
  gray=np.asarray(gray);K=np.asarray(K,float);xy=np.asarray(xy,np.float32)
  if gray.shape!=(96,128) or gray.dtype!=np.uint8 or K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0 or xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all() or np.any((xy[:,0]<0)|(xy[:,0]>127)|(xy[:,1]<0)|(xy[:,1]>95)):raise ValueError('invalid image, camera matrix, or query points')
  if len(xy)==0:return np.empty(0,np.float32)
  yy,xx=np.mgrid[:96,:128].astype(np.float32);x=torch.from_numpy(np.stack((gray.astype(np.float32)/255,(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1])).astype(np.float32)[None]);p=torch.from_numpy(xy[None])
  with torch.inference_mode():return torch.exp(self.model(x,p))[0].numpy()
