"""finalize.py: after rerunB (top20 x3 reps): cluster top trials in normalized param space, pick up to 5 diverse basins, build 3 reps, val749 3 reps, viobench check, sha."""
import sys,json,math,subprocess,shutil
sys.path.insert(0,'pylib')
import lib
from sweepB import P,defs
from concurrent.futures import ThreadPoolExecutor
S=lib.S;VAL=lib.G/'pools/val749'
top=json.load(open(S/'sweepB_top20.json'))
def vec(p):
    v=[]
    for k,(kd,lo,hi,b) in P.items():
        x=p[k]
        v.append((math.log(x)-math.log(lo))/(math.log(hi)-math.log(lo)) if kd=='log' else (x-lo)/(hi-lo))
    return v
def dist(a,b): return math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/len(a))
G0=2.3827
EX=[int(x) for x in __import__('os').environ.get('EXCL','').split(',') if x]
cand=[o for o in top if o['n'] not in EX and o['nfail']==0 and o['peakS']<=5.9 and o['gain']>G0]
cand.sort(key=lambda o:o['obj'])
sel=[]
for o in cand:
    if all(dist(vec(o['params']),vec(s['params']))> float(__import__('os').environ.get('THR','0.22')) for s in sel): sel.append(o)
    if len(sel)==int(__import__('os').environ.get('NSEL','5')): break
print('selected',[(o['n'],round(o['gain'],3)) for o in sel],flush=True)
def one(a):
    o,k=a;p=dict(o['params']);p['PIXEL_STD']=p['PIXEL_STD']*[1,1.01,0.99][k]
    nm=f's1B{o["n"]}_r{k}';w=lib.build(nm,S/'tav_s1.c',lib.BASE2+' '+defs(p))
    d=S/'final'/nm;d.mkdir(parents=True,exist_ok=True);shutil.copy(w,d/'solution.wasm');(d/'flags.txt').write_text(lib.BASE2+' '+defs(p)+'\n')
    lib.evalpool(f'st_{nm}',d/'solution.wasm',VAL,cleanup=True)
    return nm,lib.sha(d/'solution.wasm')[:8]
with ThreadPoolExecutor(3) as ex: R=list(ex.map(one,[(o,k) for o in sel for k in range(3)]))
json.dump(dict(sel=sel,shas=R),open(S/'final_sel'+__import__('os').environ.get('SUF','')+'.json','w'),indent=1)
open(S/'finalize'+__import__('os').environ.get('SUF','')+'.done','w').write('x')
