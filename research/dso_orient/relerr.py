import sys,numpy as np,dso
f=sys.argv[1]; tag=sys.argv[2]; d=np.load(f'out/{tag}/{f}.npz'); R=d['R']; n=len(R)
G=np.loadtxt(dso.CD+f+'/gt_rel.tum')[:,1:8]; fl=dso.Flight(f)
tot=0;cum=[]
for k in range(10,n,10):
    rel=dso.Log(R[k-10].T@R[k]); g=dso.Log(dso.q2R(G[k-10,3:7]).T@dso.q2R(G[k,3:7])); gy=dso.Log(np.linalg.multi_dot([fl.dRf[j] for j in range(k-10,k)]))
    e=rel-g; print(k,'rel err mrad dso %.1f (%s) gyro %.1f | abs err deg %.2f'%(np.linalg.norm(e)*1e3,np.round(e*1e3,1),np.linalg.norm(gy-g)*1e3,np.degrees(np.linalg.norm(dso.Log(R[k]@dso.q2R(G[k,3:7]).T)))))
