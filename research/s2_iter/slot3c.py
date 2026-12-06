import sys
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/s2_iter')
from slot3 import *
c=dict(B149);c['GOV_B']=4.3e6
run('b149g43',c,'')
open(S2/'slot3c.done','w').write('x')
