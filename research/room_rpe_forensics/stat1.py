import json,numpy as np
R=[]
for t in('hi','ctl'):
    for r in json.load(open(f'ana_{t}.json'))['rows']: r['grp']=t;R.append(r)
J=np.array([r['J'] for r in R]);dist=np.array([r['dist'] for r in R])
print('N',len(R),'J pct',np.percentile(J,[50,90,99]),'share of sum J^2 in top5% windows',(np.sort(J**2)[-len(J)//20:].sum()/(J**2).sum()).round(2))
rel=J/(dist+0.3)
def sp(x,y):
    m=~(np.isnan(x)|np.isnan(y));x=x[m];y=y[m]
    return np.corrcoef(np.argsort(np.argsort(x)),np.argsort(np.argsort(y)))[0,1]
keys=['wgt','wgtmax','dist','rot_gt','rot_err','wm','live','live_min','nlost','nlost_max','nlost_end','govk','govnb','rows','units','nis_m','gate_rate','kfail_rate','nonconv_rate','kerr_rate','kbound_rate','kshift_m','kshiftmax','kit_m','att_sum','tri_rate','trigate_rate','posstd','yawstd','exp','sv0','st2']
top=rel>=np.percentile(rel,95);mid=(rel<np.percentile(rel,60))
print('%-12s %7s %7s | %9s %9s'%('signal','sp(J)','sp(rel)','top5%','bottom60%'))
for k in keys:
    v=np.array([r.get(k,np.nan) for r in R],float)
    print('%-12s %7.2f %7.2f | %9.3f %9.3f'%(k,sp(J,v),sp(rel,v),np.nanmean(v[top]),np.nanmean(v[mid])))
