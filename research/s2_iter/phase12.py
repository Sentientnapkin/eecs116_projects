import sys,json
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/s2_iter')
from s2lib import *
from concurrent.futures import ThreadPoolExecutor
# ablations (task1) + hybrids (task2)
CF={}
for g in 'abcdef': CF['rev_'+g]=revert(B149,g)
H={'h_cd':'cd','h_ade':'ade','h_acd':'acd','h_bcd':'bcd','h_ace':'ace','h_abcd':'abcd'}  # B149 with groups reverted
for n,g in H.items(): CF[n]=revert(B149,g)
# g38d100 + only helping groups filled in later via phase2 file if present
import os
if os.path.exists(S2/'extra_cfg.json'):
    for n,gs in json.load(open(S2/'extra_cfg.json')).items():
        q=dict(BASE)
        for g in gs:
            for k in GROUPS[g]: q[k]=B149[k]
        CF[n]=q
def one(n):
    if os.path.exists(S2/'res'/(n+'.json')): return
    try:
        names=run_cfg(n,CF[n]);r=summarize(names)
        from s2lib import lib as L
        r['twin']=L.score('s2_'+n);r['params']=CF[n]
        json.dump(r,open(S2/'res'/(n+'.json'),'w'),default=str)
    except Exception as e: open(S2/'logs'/(n+'.err'),'w').write(repr(e))
with ThreadPoolExecutor(2) as ex: list(ex.map(one,list(CF)))
open(S2/'phase12.done','w').write('x')
