import sys,json,numpy as np
H={20:'1s',40:'2s',100:'5s',200:'10s'}
def load(p):
    d=json.load(open(p+'.surv.json'));s=np.load(p+'.seeds.npy');return d,s
def line(p,strong_pct=70,thr=None):
    d,s=load(p);r=d['rows'];o=[p.split('/')[-1]]
    for T in (20,40,100,200):
        x=[a for a in r if a['T']==T];den=sum(a['den'] for a in x);num=sum(a['num'] for a in x);e=np.concatenate([a['err'] for a in x]+[np.zeros(0)])
        o.append('%s %.3f med %.2f p<1px %.2f'%(H[T],num/max(den,1),np.median(e) if len(e) else np.nan,(e<1).mean() if len(e) else np.nan))
    # drop rate within 1s (self-drop, GT in FOV at 20) ; strong = top (100-pct)% seeds by min-eig
    sc,au,fu,ca=s[:,1],s[:,2],s[:,3],s[:,4];ref=np.load(sys.argv[1]+'.seeds.npy')[:,1];th=np.percentile(ref,strong_pct)
    for nm,m in (('strong',sc>=th),('weak',sc<th)):
        den=m&(fu>=20);drop=den&(au<20)&(ca==1);gtd=den&(au<20)&(ca==2)
        o.append('%s drop1s self %.3f err %.3f (n %d)'%(nm,drop.sum()/max(den.sum(),1),gtd.sum()/max(den.sum(),1),den.sum()))
    print(' | '.join(o))
    c=d.get('cal',{})
    if c: print('   cal(age bin: md2 mean [ideal 2], cov95 [0.95], sigma_px, n): '+' ; '.join('%s:%.2f %.2f %.2f n%d'%(k,v['md']/max(v['n'],1),v['cov']/max(v['n'],1),v['sg']/max(v['n'],1),v['n']) for k,v in sorted(c.items())))
for p in sys.argv[1:]: line(p)
