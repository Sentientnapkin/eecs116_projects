import json,sys,itertools,numpy as np
tag=sys.argv[1]; rows=json.load(open(f'res/bench_{tag}.json'))
ids=sorted(set(r['id'] for r in rows)); A=set(ids[0::2]); 
T=[r for r in rows if r['true']]; print('queries',len(rows),'true',len(T))
def rec(key,k,rs):
    return np.mean([any(j in r['true'] for j in r[key][:k]) for r in rs])
for nm,key,ks in (('filter-pose','fc',[1,2,4]),('desc','oe',[1,2,4,6,10,20]),('raw16x12','orr',[1,4,10,20])):
    print(nm,' '.join(f'R@{k}={rec(key,k,T):.3f}' for k in ks),'| halfA/B @4',f"{rec(key,4,[r for r in T if r['id'] in A]):.3f}/{rec(key,4,[r for r in T if r['id'] not in A]):.3f}")
print('union fc+desc6',np.mean([any(j in r['true'] for j in set(r['fc'])|set(r['oe'][:6])) for r in T]))
# end-to-end
E=[]  # per candidate arrays
for qi,r in enumerate(rows):
    for c in r['res']: E.append((qi,r['id'] in A,c['infc'],c['cover'],c['cr'],c['rms'],c['sig'],c['cos'],c['cost'],c['terr']<.10 and c['rerr']<3,c['terr'],c['rerr'],c['rk']))
E=np.array(E,float); NT=len(T); print('cands',len(E))
def evalg(sub,g,only):
    m=sub&(E[:,3]>=g[0])&(E[:,4]<=g[1])&(E[:,5]<=g[2])&(E[:,6]<=g[3])&(E[:,7]>=g[4])
    if only=='fc': m&=E[:,2]==1
    if only=='desc': m&=(E[:,12]<6)
    idx=np.where(m)[0]
    if not len(idx): return 0,0,0,[]
    best={}
    for i in idx:
        q=E[i,0]
        if q not in best or E[i,8]<E[best[q],8]: best[q]=i
    b=list(best.values()); ok=E[b,9]; return len(b),ok.sum(),ok.sum()/len(b),b
grid=list(itertools.product([0.3,0.5,0.7],[0.6,0.8,1.0],[0.5,0.8,1.2,2],[0.05,0.1,0.2,1],[-1,0.5,0.7,0.8,0.9]))
def trueq(sub): return len(set(E[sub&(E[:,9]==1),0].astype(int)))
for only in ('fc','all'):
  for pt in (.95,.98):
    for tn,(tu,te) in (('tune A->test B',(E[:,1]==1,E[:,1]==0)),('tune B->test A',(E[:,1]==0,E[:,1]==1))):
        nT=sum(1 for r in T if (r['id'] in A)==(tu is not None and tn.startswith('tune A')))
        best=None
        for g in grid:
            n,k,p,_=evalg(tu,g,only)
            if n>=20 and p>=pt+0.005 and (best is None or k>best[0]): best=(k,g,p)
        if best is None: print(only,pt,tn,'no gate'); continue
        n,k,p,b=evalg(te,best[1],only); nTt=sum(1 for r in T if (r['id'] in A)!=tn.startswith('tune A')) 
        print(f'{only:3s} P>={pt} {tn}: tune rec={best[0]/ (938-nTt):.3f} P={best[2]:.3f}  TEST acc={n} correct={int(k)} rec={k/nTt:.3f} prec={p:.3f} med_t={np.median(E[b,10])*100 if len(b) else 0:.1f}cm med_r={np.median(E[b,11]) if len(b) else 0:.2f}deg  gate={best[1]}')
print('--debug'); ok=E[:,9]==1; print('cand correct frac',ok.mean(),'queries with a correct cand',len(set(E[ok,0])), 'in fc',len(set(E[ok&(E[:,2]==1),0])))
for nm,c in (('cover',3),('cr',4),('rms',5),('sig',6),('cos',7)): print(nm,np.percentile(E[ok,c],[10,50,90]).round(3),np.percentile(E[~ok,c],[10,50,90]).round(3))
print('--pareto (all data, optimistic)')
for only in ('fc','all'):
    R={}
    for g in grid:
        n,k,p,_=evalg(E[:,1]>=0,g,only)
        if n>=20:
            for pt in (.7,.8,.9,.95): 
                if p>=pt and k>R.get(pt,(0,))[0]: R[pt]=(k,p,n,g)
    print(only,{pt:(int(v[0]),round(v[1],3),v[2],v[3]) for pt,v in R.items()})
