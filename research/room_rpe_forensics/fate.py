import glob,json,numpy as np,collections
grp=json.load(open('fate_groups.json'))
bins=[(25,50),(50,100),(100,300),(300,1000),(1000,1e9)]
def bi(s):
    for i,(a,b) in enumerate(bins):
        if a<=s<b: return i
    return 0 if s<25 else 4
res={}
for d in glob.glob('/data/backups/rganapa/Sebastian/gen3/evals/rf_fate/pool_fate/rf*/*/'):
    ep=d.rstrip('/').split('/')[-1];g=grp[ep]
    B=collections.defaultdict(lambda:dict(n=0,age=[],why=collections.Counter(),rej=collections.Counter(),used=0,rows=0,lost=0))
    for l in open(glob.glob(d+'report/logs/*/stderr.txt')[0]):
        t=l.split()
        if not t or t[0] not in'BKRU' or len(t[0])>1: continue
        if t[0]=='B': B[bi(float(t[2]))]['n']+=1
        elif t[0]=='K':
            b=B[bi(float(t[1]))];b['age'].append(int(t[2]));b['why'][int(t[4])]+=1;b['lost']+=1
        elif t[0]=='R': B[bi(float(t[1]))]['rej'][int(t[3])]+=1
        elif t[0]=='U': b=B[bi(float(t[1]))];b['used']+=1;b['rows']+=int(t[3])
    for k,b in B.items():
        r=res.setdefault(g,{}).setdefault(k,dict(n=0,age=[],why=collections.Counter(),rej=collections.Counter(),used=0,rows=0))
        r['n']+=b['n'];r['age']+=b['age'];r['why']+=b['why'];r['rej']+=b['rej'];r['used']+=b['used'];r['rows']+=b['rows']
out=[]
for g in('500bc','bffc','3cc7'):
    for k in range(5):
        r=res[g].get(k)
        if not r or not r['n']:continue
        a=np.array(r['age']) if r['age'] else np.array([0])
        s=lambda x:100*(a>=x).mean()
        w=r['why'];tot=max(sum(w.values()),1)
        out.append('%s %-9s births=%5d  surv>=1/5/20f: %3.0f/%3.0f/%3.0f%%  MSCKFfeat/birth=%.2f rows/birth=%.2f | death why(0 fb/out,1 border,2 notex,3 err): %s | rej(1 minobs,2 tri,4 chi2): %s'%(g,bins[k],r['n'],s(1),s(5),s(20),r['used']/r['n'],r['rows']/r['n'],{x:round(100*w[x]/tot) for x in sorted(w)},dict(r['rej'])))
print('\n'.join(out));open('fate_out.txt','w').write('\n'.join(out))
