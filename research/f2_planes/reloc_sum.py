import json,sys,numpy as np
for tag in sys.argv[1:]:
    R=json.load(open(f'res/reloc_{tag}.json')); T=[r for r in R if r['true']]; 
    print(tag,'queries',len(R),'true-revisit queries',len(T),'with cand',sum(1 for r in T if r['cands']),'cand but no-true-cand',sum(1 for r in T if r['cands'] and not set(r['cands'])&set(r['true'])))
    for mi in (8,12,16,25):
        acc=[r for r in R if r['best'] and r['best']['ninl']>=mi]
        v=[r for r in acc if r['best']['gtdist']<1.5 and r['best']['fw']<60]
        good=[r for r in acc if r['best']['terr']<0.25 and r['best']['rerr']<5]
        det=[r for r in T if r['best'] and r['best']['ninl']>=mi and r['best']['jtrue']]
        te=np.array([r['best']['terr'] for r in v]); re=np.array([r['best']['rerr'] for r in v])
        s='min_inl %2d accepted %4d  precision(valid pair) %.2f  precision(err<25cm,5deg) %.2f  detection %.2f'%(mi,len(acc),len(v)/max(1,len(acc)),len(good)/max(1,len(acc)),len(det)/max(1,len(T)))
        if len(v): s+='  | valid: terr med %.3f p90 %.3f m  rerr med %.2f p90 %.2f deg'%(np.median(te),np.percentile(te,90),np.median(re),np.percentile(re,90))
        print(s)
