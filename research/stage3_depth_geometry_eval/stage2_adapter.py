"""Adapter for the stage2 depth model, returning optical-axis depth in meters."""
import importlib.util
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
DEPTH=Path(__file__).resolve().parents[1]/'stage2_depth_full'
def load(checkpoint):
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('stage2_model',DEPTH/'model.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod); ck=torch.load(checkpoint,map_location='cpu',weights_only=False);net=mod.build_model(torch,16,.1,100.);net.load_state_dict(ck['model']);net.eval();return net,{k:ck.get(k) for k in ('stage','manifest_sha256','epoch_completed','warmstart_checkpoint_sha256')}
def predict(net,gray,K):
 gray=gray.astype(np.float32)/255.;h,w=gray.shape;yy,xx=np.mgrid[:h,:w].astype(np.float32);image=torch.from_numpy(np.stack([gray,(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1]])[None].astype(np.float32))
 with torch.no_grad():return F.interpolate(torch.exp(net(image))[:,None],size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy()
