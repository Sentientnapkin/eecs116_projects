import numpy as np,glob
P='/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf/trackb/'
R={}
for p in glob.glob(P+'out/*.npy'):
    d=np.load(p,allow_pickle=True)[0]; R[d['name']]=d
def sc(n): return 'forest' if '-fo-' in n else 'room' if '-ro-' in n else 'wh'
out=[]
def pr(s): out.append(s); print(s)
for g in ('room','wh','forest'):
    fs=[n for n in R if sc(n)==g and 'rows' in R[n]]
    pr(f'\n== {g} n={len(fs)}')
    pr('frac (inlier length frac) / prom per flight: median frac %.2f prom %.2f'%(np.median([R[n]['frac'] for n in fs]),np.median([R[n]['prom'] for n in fs])))
    for lab,(t0,t1) in (('30-60s',(30,60)),('10-30s',(10,30))):
        e3=[];ey=[];pe=[];per=[]
        for n in fs:
            d=R[n]; T=d['T'][d['rows'][:,0].astype(int)]; a=d['rows']; ok=np.isfinite(a[:,1])&(T>=t0)&(T<t1)
            if ok.sum()<5: continue
            e3.append(np.median(a[ok,1])); ey.append(np.median(np.abs(a[ok,2]))); pe.append(np.median(np.abs(a[ok,3]))); per.append(np.median(a[ok,5]))
        pr(f'{lab}: per-flight median over flights: 3dof err {np.median(e3)*1e3:.1f} mrad, |yaw| {np.median(ey)*1e3:.1f} mrad (mean {np.mean(ey)*1e3:.1f}), prior(g38) |yaw| {np.median(pe)*1e3:.1f} (mean {np.mean(pe)*1e3:.1f}); claimed yaw sigma {np.median(per)*1e3:.1f}; flights with yaw med<=10mrad: {np.mean(np.array(ey)<=0.01):.2f}, <=20: {np.mean(np.array(ey)<=0.02):.2f}')
open(P+'b0_summary.txt','w').write('\n'.join(out))
# detection-confidence table
pr('\nper-flight (frac, prom, yaw30-60 mrad):')
import collections
for g in ('room','wh','forest'):
    v=[]
    for n in R:
        if sc(n)!=g or 'rows' not in R[n]: continue
        d=R[n];T=d['T'][d['rows'][:,0].astype(int)];a=d['rows'];ok=np.isfinite(a[:,2])&(T>=30)
        v.append((round(d['frac'],2),round(d['prom'],1),round(float(np.median(np.abs(a[ok,2])))*1e3,1) if ok.sum() else None))
    pr(g+' '+str(v[:40]))
open(P+'b0_summary.txt','w').write('\n'.join(out))
