"""re-evaluate top-20 B trials with reps 1,2 (PIXEL_STD*[1.01,0.99]); writes sweepB_top20.json. usage: python rerunB.py [N]"""
import sys,json,os
sys.path.insert(0,'pylib')
import optuna,lib
from sweepB import P,defs
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from concurrent.futures import ThreadPoolExecutor
S=lib.S;POOL=lib.ST/'pools/v2_72'
N=int(sys.argv[1]) if len(sys.argv)>1 else 20
optuna.logging.set_verbosity(optuna.logging.ERROR)
s=optuna.load_study(study_name='B',storage=JournalStorage(JournalFileBackend(str(S/'sweepB.journal'))))
top=sorted([x for x in s.trials if x.value is not None and x.value<40],key=lambda x:x.value)[:N]
def one(a):
    t,k=a;p=dict(t.params);p['PIXEL_STD']=p['PIXEL_STD']*[1,1.01,0.99][k]
    tag=f'sBt{t.number:04d}_{k}'
    w=lib.build(tag,S/'tav_s1.c',lib.BASE2+' '+defs(p))
    lib.evalpool(f'st_{tag}_r0',w,POOL);return t.number,k,lib.score(tag),lib.nfail(f'st_{tag}_r0')
with ThreadPoolExecutor(5) as ex: R=list(ex.map(one,[(t,k) for t in top for k in (1,2)]))
out=[]
for t in top:
    rr=[t.user_attrs['res']]+[dict(r[2],nfail=r[3]) for r in R if r[0]==t.number]
    out.append(dict(n=t.number,params=t.params,runs=rr,cal=sum(r['cal'] for r in rr)/len(rr),tail5=sum(r['tail5'] for r in rr)/len(rr),peakS=max(r['peakS'] for r in rr),nfail=sum(r['nfail'] for r in rr)))
for o in out:
    import statistics as st
    o['obj']=o['cal']+0.25*o['tail5']
    # gain from mean cal, max peak
    o['gain']=lib.score_gain(o['cal'],o['peakS']) if hasattr(lib,'score_gain') else None
json.dump(out,open(S/'sweepB_top20.json','w'),indent=1)
open(S/'rerunB.done','w').write('x')
