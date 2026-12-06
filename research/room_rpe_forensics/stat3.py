import glob,json,numpy as np,sys
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects')
G='/data/backups/rganapa/Sebastian/gen3/evals/'
rows=[]
for t in('hi','ctl'):
    a=json.load(open(f'ana_{t}.json'))['ate']
    for d in glob.glob(G+f'rf_dump_pool_{t}/pool_{t}/rf*/*/'):
        ep=d.rstrip('/').split('/')[-1]
        f=glob.glob(d+'report/logs/*/stderr.txt')[0]
        S=np.array([l.split()[1:] for l in open(f) if l.startswith('S ')],float)
        D=np.array([l.split()[1:] for l in open(f) if l.startswith('D ')],float)
        live=S[:,1];kf=S[:,12];detnew=S[:,17];kcalls=D[:,12]
        rows.append(dict(t=t,ep=ep,ate=a[ep],live=live.mean(),frac_lt8=(live<8).mean(),frac_lt15=(live<15).mean(),births=detnew.mean(),kdeaths=kf.mean(),kcalls=kcalls.mean(),life=live.mean()/max(kf.mean()+1e-9,1e-9),wm=D[:,1].mean(),rows=S[:,5].mean(),nb=S[:,6].mean()))

import collections
keys=[k for k in rows[0] if k not in('t','ep')]
for g in('hi','ctl'):
    L=[r for r in rows if r['t']==g];print(g,{k:round(float(np.mean([r[k] for r in L])),3) for k in keys})
rows.sort(key=lambda r:r['ate'])
for r in rows: print(r['ep'][-7:],r['t'],' '.join('%s=%.2f'%(k,r[k]) for k in keys))
def rk(x): return np.argsort(np.argsort(x))
for k in keys:
    print(k,'sp(ate)=%.2f'%np.corrcoef(rk([r['ate'] for r in rows]),rk([r[k] for r in rows]))[0,1])
