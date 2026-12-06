"""att.py SET : compute causal Mahony tilt-filter quaternions for all flights in data/SET -> data/att_SET.pt (stored fp32, with ids)"""
import sys,glob,torch; sys.path.insert(0,'.')
from common import *
S=sys.argv[1]; fs=sorted(glob.glob(D+f'data/{S}/*.npz')); out={}
for i in range(0,len(fs),100):
    d=load_set(fs[i:i+100],'cuda'); q=mahony(d['gyro'].float().cuda(),d['acc'].float().cuda()).cpu()
    for j,fid in enumerate(d['ids']): out[fid]=q[j,:d['L'][j]].clone()
    print(S,i,flush=True)
torch.save(out,D+f'data/att_{S}.pt')
