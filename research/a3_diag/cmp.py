import sys, numpy as np, torch
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj')
import lvt
from lvt import *
torch.set_num_threads(4)
cfg=parse('imuf3:imu=1;f3=1')[0]; net=make(cfg); net.load_state_dict(torch.load('/data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj/runs/s1/imuf3_best.pt',map_location='cpu')); net.eval()
def rd(fn):
    L=open(fn).read().split('\n'); F=[]; cur=None
    for l in L:
        if l.startswith('VTD'): cur={'ib':int(l.split()[3]),'ia':int(l.split()[2])}; F.append(cur)
        elif cur is not None and l[:3] in('VTV','VTI','VTG','VTO'):
            v=l[4:].split()
            cur[l[:3]]=np.array(v,dtype=np.float64)
    return [f for f in F if all(k in f for k in('VTV','VTI','VTG','VTO')) and len(f['VTG'])==7*3072]
for fl in ['s3v3va-fo-9300451','s3v3va-ro-9300035','s3v3va-wa-9300327']:
    F=rd(f'dump/{fl}.txt'); ph={}
    for p in (0,1):
        ph[p]=add_gw(D([f'cache1/{fl}.npz'],'cpu',(p,)))
    print(fl,'fires',len(F))
    for f in F:
        ib=f['ib']; p=ib%5; Dd=ph[p]; j=ib//5  # b anchor index; a = j-1
        g=torch.tensor([j-1]); img,vec,tgt=build3(Dd,g,False,None,1); imu=imu_feats(Dd,g,None)
        iC=torch.tensor(f['VTG'],dtype=torch.float32).view(1,7,48,64); vC=torch.tensor(f['VTV'],dtype=torch.float32).view(1,19); uC=torch.tensor(f['VTI'],dtype=torch.float32).view(1,42)
        with torch.no_grad():
            oC=net(iC,vC,uC); oP=net(img,vec,imu)
        outC=np.concatenate([oC[0][0,1].numpy(),oC[1][0,1].numpy()]); outP=np.concatenate([oP[0][0,1].numpy(),oP[1][0,1].numpy()])
        d=lambda a,b:float((a-b).abs().max())
        print(f' ib {ib} ph{p} | net(Cin) vs Cout {np.abs(outC-f["VTO"]).max():.2e} | Cout {np.round(f["VTO"][:3],3)} PyOut {np.round(outP[:3],3)} dout {np.abs(outP-f["VTO"]).max():.3f} | vec {d(vec,vC):.3g} imu {d(imu,uC):.3g} img x0 {d(img[:,0],iC[:,0]):.3g} x1 {d(img[:,1],iC[:,1]):.3g} x2 {d(img[:,2],iC[:,2]):.3g} m1 {d(img[:,3],iC[:,3]):.3g} m2 {d(img[:,4],iC[:,4]):.3g}')
