import numpy as np,sys
P='/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf/trackb/'
R=np.load(P+(sys.argv[1] if len(sys.argv)>1 else 'b1_res_po_d80.npy'),allow_pickle=True)[0]
def sc(n): return 'forest' if '-fo-' in n else 'room' if '-ro-' in n else 'wh'
for g in ('room','wh','forest'):
    fs=[n for n in R if sc(n)==g]
    ey=[];pe=[];sy=[];fr=[];pr=[];co=[]
    for n in fs:
        d=R[n]; a=d['rows']; fr.append(d['frac']); pr.append(d['prom']); co.append(d['coh'])
        if len(a)<5: continue
        T=a[:,0]*0.05; ok=T>=30
        if ok.sum()<5: ok=T>=10
        ey.append(np.median(np.abs(a[ok,1]))); pe.append(np.median(np.abs(a[ok,2]))); sy.append(np.median(a[ok,4]))
    print(f'{g} n={len(fs)} |yaw| median over flights {np.median(ey)*1e3:.1f} mrad (<=6: {np.mean(np.array(ey)<=.006):.2f}, <=10: {np.mean(np.array(ey)<=.01):.2f}); prior(sf80) {np.median(pe)*1e3:.1f}; claimed sy {np.median(sy)*1e3:.1f}')
    print('   anchor frac q10/50/90 %.2f %.2f %.2f ; prom %.2f %.2f %.2f ; coh %.2f %.2f %.2f'%(*np.percentile(fr,[10,50,90]),*np.percentile(pr,[10,50,90]),*np.percentile(co,[10,50,90])))
# trigger rules
rows=[(sc(n),R[n]['frac'],R[n]['prom'],R[n]['coh'],np.median(np.abs(R[n]['rows'][R[n]['rows'][:,0]*0.05>=10,1])) if len(R[n]['rows'])>5 else np.nan) for n in R]
for fr_,pm,ch in ((0.5,1.5,0.3),(0.6,1.5,0.4),(0.7,2,0.4),(0.6,2,0.5),(0.5,2.5,0.5),(0.7,1.5,0.5)):
    s=[]
    for g in ('forest','room','wh'):
        v=[r for r in rows if r[0]==g]; t=[r[4] for r in v if r[1]>=fr_ and r[2]>=pm and r[3]>=ch]
        s.append(f'{g} {len(t)}/{len(v)}'+(f' med {np.nanmedian(t)*1e3:.1f}mrad' if t else ''))
    print(fr_,pm,ch,' | '.join(s))
