import json,numpy as np,collections
R=[]
for t in('hi','ctl'):
    for r in json.load(open(f'ana_{t}.json'))['rows']: r['grp']=t;R.append(r)
by=collections.defaultdict(list)
for r in R: by[r['ep']].append(r)
def rk(x): return np.argsort(np.argsort(x))
# within-flight spearman averaged
keys=['wgt','wgtmax','live','live_min','rows','govnb','kfail_rate','nonconv_rate','kshift_m','nis_m','posstd','yawstd','rot_gt','dist']
print('within-flight mean spearman with J (hi flights only)')
for k in keys:
    cs=[]
    for ep,L in by.items():
        if L[0]['grp']!='hi':continue
        J=np.array([r['J'] for r in L]);v=np.array([r[k] for r in L],float)
        if np.std(v)<1e-9:continue
        cs.append(np.corrcoef(rk(J),rk(v))[0,1])
    print(' %-10s %.2f'%(k,np.mean(cs)))
# event study around turns: windows where wgt in top10% of flight
print('event study: lag (0.5s steps) rel to turn-start window: mean live, mean J, mean wgt')
acc=collections.defaultdict(lambda:[[],[],[]])
for ep,L in by.items():
    w=np.array([r['wgt'] for r in L]);th=np.percentile(w,90)
    for i,r in enumerate(L):
        if w[i]>=th and (i==0 or w[i-1]<th):
            for lag in range(-2,7):
                if 0<=i+lag<len(L):
                    a=acc[lag];a[0].append(L[i+lag]['live']);a[1].append(L[i+lag]['J']);a[2].append(L[i+lag]['wgt'])
for lag in sorted(acc): print(lag,[round(float(np.mean(x)),3) for x in acc[lag]],len(acc[lag][0]))
allj=np.array([r['J'] for r in R]);print('overall mean live %.1f J %.3f'%(np.mean([r['live'] for r in R]),allj.mean()))
# collapse events: windows with live<15 : how many, share of J^2
lv=np.array([r['live'] for r in R]);print('live<15 windows %.1f%% of windows, %.0f%% of J^2'%(100*(lv<15).mean(),100*(allj[lv<15]**2).sum()/(allj**2).sum()))
for lo,hi in((0,8),(8,15),(15,25),(25,40),(40,200)):
    m=(lv>=lo)&(lv<hi);print('live[%d,%d): n=%d meanJ=%.3f median=%.3f meanwgt=%.2f'%(lo,hi,m.sum(),allj[m].mean(),np.median(allj[m]),np.mean([r['wgt'] for r,mm in zip(R,m) if mm])))
