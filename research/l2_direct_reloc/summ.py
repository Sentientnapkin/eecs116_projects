import json,sys,numpy as np
for tag in sys.argv[1:]:
    R=json.load(open(f'res/bench_{tag}.json')); T=[r for r in R if r['true']]
    print(tag,'queries',len(R),'true-revisit',len(T),'with cand',sum(1 for r in T if r['cands']))
    # per query best candidate by lowest cost
    def pick(r):
        c=[x for x in r['res'] if x['cover']>0.0]
        return min(c,key=lambda x:x['cost']) if c else None
    P=[(r,pick(r)) for r in R]
    for cv,cs,rm in ((0.3,0.15,0.9),(0.4,0.1,0.8),(0.5,0.08,0.7),(0.5,0.05,0.6),(0.6,0.05,0.5)):
        acc=[(r,b) for r,b in P if b and b['cover']>=cv and b['cost']<=cs and b['rms']<=rm]
        ok=[(r,b) for r,b in acc if b['terr']<0.10 and b['rerr']<3 and b['jtrue']]
        good=[(r,b) for r,b in acc if b['terr']<0.10 and b['rerr']<3]
        okT=[1 for r,b in acc if r['true'] and b['jtrue'] and b['terr']<0.10 and b['rerr']<3]
        te=np.array([b['terr'] for r,b in acc if r['true'] and b['jtrue']]); re=np.array([b['rerr'] for r,b in acc if r['true'] and b['jtrue']])
        s='cover>=%.1f cost<=%.2f rms<=%.1f acc %4d precision(10cm,3deg) %.3f recall %.3f'%(cv,cs,rm,len(acc),len(good)/max(1,len(acc)),len(okT)/max(1,len(T)))
        if len(te): s+=' | accepted-true med terr %.3f rerr %.2f'%(np.median(te),np.median(re))
        print(s)
    allb=[b for r,b in P if b and r['true']]
    if allb: print(' ungated true-queries: med terr0 %.3f -> %.3f   rerr0 %.2f -> %.2f ; frac(<5cm,1.5deg) %.3f (<10,3) %.3f'%(np.median([b['terr0'] for b in allb]),np.median([b['terr'] for b in allb]),np.median([b['rerr0'] for b in allb]),np.median([b['rerr'] for b in allb]),np.mean([(b['terr']<.05 and b['rerr']<1.5) for b in allb]),np.mean([(b['terr']<.1 and b['rerr']<3) for b in allb])))
    # gate grid: best recall at precision >=0.95 / 0.98 (err<10cm,3deg), and median err of those
    import itertools
    for pmin in (0.95,0.98):
        best=None
        for cv,cs,rm,cr,sg in itertools.product((0.2,0.35,0.5,0.65),(0.02,0.04,0.07,0.1,0.15),(0.4,0.6,0.8),(0.3,0.5,0.8,2),(0.03,0.06,0.1,1)):
            acc=[(r,b) for r,b in P if b and b['cover']>=cv and b['cost']<=cs and b['rms']<=rm and b.get('cr',0)<=cr and b['sig']<=sg]
            if len(acc)<20: continue
            pr=np.mean([b['terr']<.1 and b['rerr']<3 for r,b in acc]); 
            if pr<pmin: continue
            ok=[b for r,b in acc if r['true'] and b['jtrue'] and b['terr']<.1 and b['rerr']<3]
            rc=len(ok)/max(1,len(T))
            if best is None or rc>best[0]: best=(rc,pr,len(acc),np.median([b['terr'] for b in ok]) if ok else 0,np.median([b['rerr'] for b in ok]) if ok else 0,(cv,cs,rm,cr,sg))
        print(' best recall @prec>=%.2f:'%pmin,best)
