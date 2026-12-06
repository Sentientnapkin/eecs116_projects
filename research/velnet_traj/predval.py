"""predval.py RUN ARM CKPT CFG : save runs/RUN/ARM_valpred.npz for any checkpoint"""
import sys, numpy as np, torch
from lvt import *
run, arm, ck, cs = sys.argv[1:5]; cfg = parse(cs)[0]; dev = 'cuda'
vk = set(l.strip() for l in open(lv4.A2 / 'lists/val749.txt')); vfiles = [f for f in sorted((lv4.A / 'cache/val').glob('*.npz')) if f.stem in vk]
va = add_gw(D(vfiles, dev, (0,))); vas = va.starts(); n = make(cfg).to(dev); n.load_state_dict(torch.load(ck)); 
p = predict([n], [cfg], va, vas)[0]
np.savez_compressed(f'runs/{run}/{arm}_valpred.npz', mu=p[0].cpu().numpy(), lv=p[1].cpu().numpy(), y=p[2].cpu().numpy(), fid=va.fid[vas].cpu().numpy(), pos=va.pos[vas].cpu().numpy(), names=np.array(va.names))
