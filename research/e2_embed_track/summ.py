import sys,json,numpy as np,glob
def surv(p):
    r=json.load(open(p+'.surv.json'));out={}
    for T in (20,40,100,200):
        x=[a for a in r if a['T']==T];den=sum(a['den'] for a in x);num=sum(a['num'] for a in x);e=np.concatenate([a['err'] for a in x]) if x else np.array([0])
        out[T]=(num/max(den,1),den,np.median(e) if len(e) else np.nan)
    return out
def reacq(p):
    q=np.load(p+'.reacq.npy');res={}
    for h in (10,20,40,100):
        m=q[:,0]==h;s=q[m];good=s[:,4]<2.0
        # best recall at precision>=95% over threshold on margin s1-s2 and s1
        best=(0,0)
        for th in np.linspace(0,0.6,31):
            acc=(s[:,1]>0.5)&((s[:,1]-s[:,2])>th)&(s[:,5]<0.6)
            if acc.sum()>=5:
                pr=good[acc].mean();rc=(good&acc).sum()/len(s)
                if pr>=0.95 and rc>best[0]: best=(rc,pr)
        res[h]=(good.mean(),best[0],len(s))
    return res
for p in sys.argv[1:]:
    print(p);s=surv(p)
    print(' surv@1/2/5/10s',' '.join('%.3f'%s[T][0] for T in s),' n',[s[T][1] for T in s],' med err',' '.join('%.2f'%s[T][2] for T in s))
    r=reacq(p);print(' reacq(refined<2px, any-accept recall / recall@prec95) h=.5/1/2/5s',' '.join('%.3f/%.3f'%(r[h][0],r[h][1]) for h in r),[r[h][2] for h in r])
