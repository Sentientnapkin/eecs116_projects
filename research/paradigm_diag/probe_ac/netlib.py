import sys,glob,json,numpy as np,torch,torch.nn as nn; sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_ac')
from common import *
dev='cuda'; K=50
class Set:
    def __init__(s,fs,att,W):
        s.W=W; d=load_set(fs,dev); s.ids=d['ids']; B,T=d['gyro'].shape[:2]; s.L=d['L'].to(dev)
        s.gyro=d['gyro'].float().to(dev); s.acc=d['acc'].float().to(dev); s.p=d['p'].to(dev); s.v=d['v'].to(dev).float()
        s.Rg=q2R(d['q'].float().to(dev))
        qf=torch.zeros(B,T,4,device=dev); qf[...,0]=1
        for i,f in enumerate(s.ids): qf[i,:len(att[f])]=att[f].to(dev)
        s.upf=q2R(qf)[:,:,2,:]
    def x(s,b,e):
        W=s.W; ar=torch.arange(-W+1,1,device=dev); idx=e[...,None]+ar; bb=b[...,None].expand_as(idx)
        g=s.gyro[bb,idx]/2.0; ac=s.acc[bb,idx]/10.0
        return torch.cat([g.flatten(-2),ac.flatten(-2),s.upf[b,e],s.upf[b,e-W+1]],-1)
    def y(s,b,e):
        vb=torch.einsum('...ji,...j->...i',s.Rg[b,e],s.v[b,e]); db=torch.einsum('...ji,...j->...i',s.Rg[b,e-K],(s.p[b,e]-s.p[b,e-K]).float())
        return torch.cat([vb,db*4.0],-1)
class Net(nn.Module):
    def __init__(s,din,w,nb=4,drop=0.1):
        super().__init__(); s.i=nn.Linear(din,w)
        s.bl=nn.ModuleList([nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w),nn.GELU(),nn.Dropout(drop),nn.Linear(w,w)) for _ in range(nb)])
        s.o=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,12))
    def forward(s,x):
        h=s.i(x)
        for b in s.bl: h=h+b(h)
        o=s.o(h); return o[...,:6],o[...,6:].clamp(-8,4)
