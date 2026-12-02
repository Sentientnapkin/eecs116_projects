import sys,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf/step0')
import ana
from ana import *
for tag in sys.argv[1:]:
    for g,fs in (('w13',FL['w13']),('room',FL['room'])):
        E_=[];S_=[]
        for f in fs:
            E,Y=run(f,tag); G=gt(f); N=min(len(E),len(G)); up=grav(f)
            ey=np.array([up@Log(q2R(E[k,3:7])@q2R(G[k,3:7]).T) for k in range(N)])
            fr=Y[:,0].astype(int); sg=np.interp(np.arange(N),fr,Y[:,7])
            E_.append(ey); S_.append(sg)
        def at(t): i=int(t/0.05)-1; return np.mean([abs(e[i]) for e in E_])*57.3, np.mean([s[i] for s in S_])*57.3
        r=np.mean([np.sqrt(np.mean((e/s)**2)) for e,s in zip(E_,S_)])
        a30,s30=at(30); a60,s60=at(60)
        print(f'{tag} {g}: |err| 30s {a30:.2f} 60s {a60:.2f} deg; sigma_yaw 30s {s30:.2f} 60s {s60:.2f} deg; rms(err/sigma) {r:.2f}; sigma growth 30->60 {s60/s30:.2f}x')
