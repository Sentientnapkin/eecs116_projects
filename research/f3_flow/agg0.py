import sys,numpy as np
rows=[]
for l in open(sys.argv[1]):
    t=l.replace('|',' ').split()
    # f3_d0-x F3D k base nal 0 fil A sigf B all a s n allgt a s drp a s n nd drpgt a s vel a v1 v2   (word 'fil','sigf','all'...)
    try:
        rows.append(dict(k=int(t[2]),base=float(t[3]),nal=int(t[4]),fil=float(t[7]),sigf=float(t[9]),ea=float(t[11]),es=float(t[12]),en=int(t[13]),ga=float(t[15]),gs=float(t[16]),da=float(t[18]),ds=float(t[19]),dn=int(t[20]),dga=float(t[23]),dgs=float(t[24]),va=float(t[26]),gv=float(t[27])))
    except Exception as e: pass
import collections
print(len(rows))
def med(x): x=[v for v in x if v>=0]; return (np.median(x),np.mean(x),len(x)) if x else None
for lo,hi in [(0,.1),(.1,.2),(.2,.35),(.35,.6),(.6,9)]:
    R=[r for r in rows if lo<=r['base']<hi]
    if not R: continue
    print('base %.2f-%.2f n=%d | filter dir med/mean %s | epi(all tracks) %s sig %.1f | epi GT-rot %s | filter sigf med %.1f | vel-dir med %s'%(lo,hi,len(R),
      '%.1f/%.1f'%med([r['fil'] for r in R])[:2],'%.1f/%.1f'%med([r['ea'] for r in R])[:2],np.median([r['es'] for r in R]),'%.1f/%.1f'%med([r['ga'] for r in R])[:2],np.median([r['sigf'] for r in R]),'%.1f'%med([r['va'] for r in R])[0]))
D=[r for r in rows if r['dn']>=4 and r['base']>=0.1]
print('dropped(n==2) groups with >=4 tracks, base>=0.1: n=%d  epi med/mean %s sig %.1f | GTrot %s | filter on same cycles %s | nTracks med %d'%(len(D),'%.1f/%.1f'%med([r['da'] for r in D])[:2],np.median([r['ds'] for r in D]),'%.1f/%.1f'%med([r['dga'] for r in D])[:2],'%.1f/%.1f'%med([r['fil'] for r in D])[:2],np.median([r['dn'] for r in D])))
print('frac cycles with >=4 drop tracks',np.mean([r['dn']>=4 for r in rows]),'median nal',np.median([r['nal'] for r in rows]),'median drop count',np.median([r['dn'] for r in rows]))
def infr(R,sk,fk):
    x=[(r['sigf']/r[sk])**2 for r in R if r[sk]<89 and r['sigf']<89]; return np.median(x),np.mean(x),len(x)
B=[r for r in rows if r['base']>=0.2]
print('info ratio epi_all/filter (base>=.2): med %.2f mean %.2f n=%d'%infr(B,'es','sigf'))
D2=[r for r in rows if r['dn']>=4 and r['base']>=0.2]
print('info ratio epi_dropped/filter (base>=.2): med %.3f mean %.3f n=%d'%infr(D2,'ds','sigf'))
print('actual filter dir err on those: med %.1f; dropped epi err med %.1f'%(np.median([r['fil'] for r in D2]),np.median([r['da'] for r in D2])))
