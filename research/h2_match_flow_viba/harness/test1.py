import sys,time,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/h2_match_flow_viba/harness')
from common import *; from vba import *; from fe_klt import KLT
sys.path.insert(0,R_ROOT+'m1_dpvo_micro'); import lib
f=sys.argv[1]; fl=Flight(f); t=time.time(); fe=KLT(); fe._tracks(fl); print('klt',time.time()-t)
t=time.time(); v=VBA(fl,fe,dict(reset=False),log=print); out=v.run(); print('vba',time.time()-t,'resets',v.nreset)
P,_=fl.sf80(); G=fl.gt[:,1:4]
ate=lambda X:np.sqrt(np.mean(np.sum((X-G)**2,1)))
print('sf80',ate(P),'vba',ate(out[:,:3]))
