#!/usr/bin/env python3
"""Export the depth model's exact float32 parameters to a C header."""
import argparse, hashlib, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'stage2_depth_full'))
from model import build_model
p = argparse.ArgumentParser(); p.add_argument('--checkpoint', type=Path, default=HERE.parent/'stage2_depth_full/depth_cnn_epoch95.pt'); p.add_argument('--output', type=Path, default=HERE/'weights.h'); a=p.parse_args()
c = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
m = build_model(torch); m.load_state_dict(c['model'], strict=True)
with a.output.open('w') as f:
 f.write('/* Generated from checkpoint sha256 '+hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()+' */\n')
 for k,v in m.state_dict().items():
  name=k.replace('.','_'); values=v.detach().flatten().tolist()
  f.write('static const float '+name+'[] = {\n')
  for i in range(0,len(values),8): f.write(','.join(float(x).hex()+'f' for x in values[i:i+8])+',\n')
  f.write('};\n')
print('exported',sum(v.numel() for v in m.state_dict().values()),'parameters to',a.output)
