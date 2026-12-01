import json,glob,sys,numpy as np,statistics as st
def spearmanr(a,b):
    r=lambda x:np.argsort(np.argsort(x)).astype(float)
    return (np.corrcoef(r(a),r(b))[0,1],)
E='/data/backups/rganapa/Sebastian/gen3/evals/'
def ate(n): return {r['id']:(r['ate'],r['setting_class']) for r in json.load(open(E+f'gg_{n}__val90.json')) if r.get('ate') is not None}
def G(n):
    out={}
    for f in glob.glob(E+f'gg_{n}/val90/*/*/report/logs/*/stderr.txt'):
        fid=f.split('/')[-5]; rows=[list(map(int,l.split()[1:])) for l in open(f) if l.startswith('G ')]
        out[fid]=np.array(rows,float)
    return out
# cols: 0 frame 1 pre 2 cap 3 rw 4 want 5 got 6 perm 7 lostrows 8 cells 9 ncell 10 detstop 11 units 12 pend 13 used_end
def met(a):
    return dict(want=a[:,4].mean(),got=a[:,5].mean(),perm=a[:,6].mean(),lost=a[:,7].mean(),cap0=(a[:,2]<=0).mean(),capfrac=(a[:,5]<a[:,4]).mean(),
      detstop=a[:,10].mean(),ncell=a[:,9].mean(),pend=a[:,12].mean(),units=a[:,11].mean(),used=a[:,13].mean(),n=len(a))
for tag,(s,u) in {'A2on':('iA5','iAU'),'A2off':('iO5','iOU')}.items():
    A,U=ate(s),ate(u); GS,GU=G(s),G(u)
    ids=[i for i in A if i in U and i in GS and i in GU]
    print(tag,'n',len(ids),'ATE',round(st.mean(A[i][0] for i in ids),4),'unl',round(st.mean(U[i][0] for i in ids),4))
    for env in ['room','warehouse','forest',None]:
        I=[i for i in ids if env is None or A[i][1]==env]
        M=[met(GS[i]) for i in I]; MU=[met(GU[i]) for i in I]
        d=np.array([A[i][0]-U[i][0] for i in I])
        print(' ',env or 'all',len(I),'dATE %.3f'%d.mean(),' '.join(f'{k} {np.mean([m[k] for m in M]):.2f}/{np.mean([m[k] for m in MU]):.2f}' for k in ['want','got','perm','lost','capfrac','detstop','ncell','pend','units','used']))
        if len(I)>5:
            print('     spearman(dATE,.)',' '.join(f'{k} {spearmanr([m[k] for m in M],d)[0]:+.2f}' for k in ['want','got','perm','lost','capfrac','detstop','ncell','pend','units']))
