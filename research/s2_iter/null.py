import sys,shutil
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/s2_iter')
from s2lib import *
import slot3
for n,p,e,ref in [('null_closed',B149,'F1_CTL=1 F1_SF=1 F1_S=-1','st_s1B149_r0'),('null_open',revert(B149,'a'),'F1_CTL=1 F1_SF=1 F1_S=1.01',None)]:
    w=lib.build('s2_'+n,slot3.SRC,lib.BASE2+' '+defs(p)+' '+e);print(n,lib.sha(w)[:8],flush=True)
