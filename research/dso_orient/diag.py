import sys,numpy as np,dso
f=sys.argv[1]; tag=sys.argv[2]; d=np.load(f'out/{tag}/{f}.npz'); R=d['R']; hl=d['hl']; n=len(R)
re,ye=dso.yaw_err(f,R); fl=dso.Flight(f); Rg=[np.eye(3)]
for k in range(n-1): Rg.append(Rg[-1]@fl.dRf[k])
re2,ye2=dso.yaw_err(f,np.array(Rg))
G=dso.np.loadtxt(dso.CD+f+'/gt_rel.tum')[:,1:8]
st=np.array([np.linalg.norm(dso.Log(R[k-1].T@R[k])-dso.Log(dso.q2R(G[k-1,3:7]).T@dso.q2R(G[k,3:7]))) for k in range(1,n)])
sg=np.array([np.linalg.norm(dso.Log(fl.dRf[k-1])-dso.Log(dso.q2R(G[k-1,3:7]).T@dso.q2R(G[k,3:7]))) for k in range(1,n)])
print('median step err mrad dso %.2f gyro %.2f'%(np.median(st)*1e3,np.median(sg)*1e3))
for k in range(0,n,max(1,n//15)): print(k,'dso %.2f gyro %.2f deg  yaw %.2f'%(np.degrees(re[k]),np.degrees(re2[k]),np.degrees(ye[k])))
