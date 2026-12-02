import torch,torch.nn as nn,torch.nn.functional as F
class G(nn.Module):
    """global descriptor, 64x48 gray -> D-d L2-normed. MACs ~240k"""
    def __init__(s,D=64):
        super().__init__()
        def ds(i,o,st): return nn.Sequential(nn.Conv2d(i,i,3,st,1,groups=i),nn.Conv2d(i,o,1),nn.BatchNorm2d(o),nn.ReLU())
        s.c0=nn.Sequential(nn.Conv2d(1,8,3,2,1),nn.BatchNorm2d(8),nn.ReLU())
        s.b=nn.Sequential(ds(8,24,2),ds(24,48,2),ds(48,96,2)); s.fc=nn.Linear(96*12,D)  # keep 4x3 spatial layout (no global pool)
    def forward(s,x):
        m=x.mean((2,3),keepdim=True); sd=x.std((2,3),keepdim=True)+1.0; x=(x-m)/sd
        return F.normalize(s.fc(s.b(s.c0(x)).flatten(1)),dim=-1)
