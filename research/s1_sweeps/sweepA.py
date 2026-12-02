"""Sweep A: log-log Pareto extremes. usage: python sweepA.py  (rounds: random lean/big, then frontier perturbation, then 3-rep of frontier)"""
import sys,os,json,random,time,threading,copy
import lib
from concurrent.futures import ThreadPoolExecutor
S=lib.S;POOL=lib.ST/'pools/v2_72';RES=S/'sweepA_results.jsonl'
BASE_DEF="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 TA_MODE=0 S1_DETECT_MIN_SCORE=100"
LEAN=dict(S1_GOV_B=[.6e6,.8e6,1.0e6,1.3e6,1.7e6,2.2e6,2.8e6],GRID=[(4,3),(5,4),(6,4),(5,5),(7,4),(8,5)],S1_GOV_VIS=[1,2],S1_EDGE=[0,1],S1_MAP_MODE=[0,1],S1_SN=[0,1],S1_LEVELS=[1,2],
 S1_KLT_R=[3,4],S1_KLT_ITERS=[3,5],S1_MAX_CLONES=[3,4,5,6,8],S1_MAX_OBS=[6,10],S1_DET_STRIDE=[4,8],S1_MAX_UPDATE_FEATURES=[6,10,20],S1_DETECT_MIN_SCORE=[100,300,1000],
 VVP_DEFER=[0,1],S1_AB_COVPROP_EVERY=[1,2,4],S1_GOV_UMAX=[0,5,40],S1_LV_NET=[0,1],S1_ROWCAP=[100000,12,20])
BIG=dict(S1_GOV_B=[1e9],GRID=[(12,8),(14,9),(16,10),(18,11),(20,12)],S1_KLT_R=[4,5,6],S1_LEVELS=[2,3],S1_KLT_ITERS=[5,8,12],S1_EDGE_N=[32,64,128],S1_EDGE_LIVE=[100,1000],
 S1_MAX_OBS=[10,14],S1_MAX_CLONES=[8,10],S1_MAX_UPDATE_FEATURES=[20,40,80],S1_DET_STRIDE=[4,2,1],S1_DET_COOL=[8,0],S1_MAP_SCAN=[24,60],S1_DETECT_MIN_SCORE=[100,30],S1_GOV_UMAX=[40,100],VVP_DEFER=[0])
def sample(space,rng):
    c={}
    for k,v in space.items():
        x=rng.choice(v)
        if k=='GRID': c['S1_GRID_X'],c['S1_GRID_Y']=x
        else: c[k]=x
    return c
def flags(c):
    f=BASE_DEF
    for k,v in c.items():
        f=f.replace('S1_DETECT_MIN_SCORE=100','') if k=='S1_DETECT_MIN_SCORE' else f
    return f+' '+' '.join(f'{k}={v:g}' if isinstance(v,float) else f'{k}={v}' for k,v in c.items())
def done():
    d={}
    if RES.exists():
        for l in open(RES): r=json.loads(l);d[r['tag']]=r
    return d
LK=threading.Lock()
def run(tag,c,kind,rep=0):
    D=done()
    key=tag if rep==0 else f'{tag}_rep{rep}'
    if key in D: return D[key]
    c=dict(c)
    if rep: c['S1_PIXEL_STD']=[0.6,0.606,0.594][rep]
    rec=dict(tag=key,cfg=c,kind=kind,rep=rep)
    try:
        lib.wait_load(150-25)
        w=lib.build(key,S/'tav_s1.c',flags(c)); rec['sha']=lib.sha(w)[:8]
        nm=f'st_s1a{key}_r0';lib.evalpool(nm,w,POOL)
        sc=lib.score(f's1a{key}');rec.update(sc or {});rec['nfail']=lib.nfail(nm)
    except Exception as e: rec['err']=str(e)[-300:]
    with LK, open(RES,'a') as f: f.write(json.dumps(rec)+'\n')
    return rec
def ok(r): return 'cal' in r and r.get('nfail',9)==0
def frontier(rs,xk='peakS',yk='cal'):
    p=sorted([r for r in rs if ok(r)],key=lambda r:r[xk]);out=[];best=9
    for r in p:
        if r[yk]<best: out.append(r);best=r[yk]
    return out
def perturb(c,space,rng):
    c=dict(c);k=rng.choice(list(space))
    if k=='GRID': c['S1_GRID_X'],c['S1_GRID_Y']=rng.choice(space['GRID'])
    else: c[k]=rng.choice(space[k])
    if rng.random()<.5:
        k=rng.choice(list(space))
        if k=='GRID': c['S1_GRID_X'],c['S1_GRID_Y']=rng.choice(space['GRID'])
        else: c[k]=rng.choice(space[k])
    return c
if __name__=='__main__':
    npar=int(sys.argv[1]) if len(sys.argv)>1 else 2
    rng=random.Random(11)
    jobs=[]
    for i in range(70): jobs.append((f'L{i:03d}',sample(LEAN,rng),'lean'))
    for i in range(40): jobs.append((f'U{i:03d}',sample(BIG,rng),'big'))
    jobs.insert(0,('L_ref',{'S1_GOV_B':3.8e6,'VVP_DEFER':0},'ref'))
    rng.shuffle(jobs[1:]) if False else None
    with ThreadPoolExecutor(npar) as ex: list(ex.map(lambda j:run(*j),jobs))
    # round 2: perturb frontier members, per side
    for rnd in (2,3):
        rs=list(done().values());jobs=[]
        for kind,space in (('lean',LEAN),('big',BIG)):
            fr=frontier([r for r in rs if r.get('kind')==kind and r['rep']==0])
            for i in range(24):
                b=fr[i%len(fr)];jobs.append((f'{kind[0].upper()}r{rnd}_{i:02d}',perturb(b['cfg'],space,rng),kind))
        with ThreadPoolExecutor(npar) as ex: list(ex.map(lambda j:run(*j),jobs))
    # final: 3-rep of the global frontier (<=10 points)
    rs=[r for r in done().values() if r['rep']==0];fr=frontier(rs)
    sel=fr if len(fr)<=10 else [fr[int(i*(len(fr)-1)/9)] for i in range(10)]
    jobs=[(r['tag'],r['cfg'],r['kind'],k) for r in sel for k in (1,2)]
    with ThreadPoolExecutor(npar) as ex: list(ex.map(lambda j:run(*j),jobs))
    open(S/'sweepA.done','w').write('done')
