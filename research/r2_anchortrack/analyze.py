import sys,glob,pickle,numpy as np,os
sys.path.insert(0,'.')
from anchor import tri,proj
ENV={'fo':'forest','ro':'room','wa':'warehouse','wh':'warehouse'}
rows=[]  # (env, def, var, e_var, e_chainref_sameobs, selected)
def resid(r,uv,idx):
    kp=np.ones(len(idx),bool);pf=None
    for it in range(2):
        if kp.sum()<3:return None
        pf=tri(r['Rwc'][idx][kp],r['pwc'][idx][kp],uv[idx][kp])
        if pf is None:return None
        pr,zz=proj(r['Rwc'][idx],r['pwc'][idx],np.tile(pf,(len(idx),1)));e=np.linalg.norm(pr-uv[idx],axis=1)*r['fxs']
        if zz.min()<0.05:return None
        kp=e<4
    eb=np.full(len(idx),np.nan)
    if kp.sum()>=4:
        for j in range(len(idx)):
            m=kp.copy();m[j]=False
            pfl=tri(r['Rwc'][idx][m],r['pwc'][idx][m],uv[idx][m])
            if pfl is None:continue
            p2,z2=proj(r['Rwc'][idx][j:j+1],r['pwc'][idx][j:j+1],pfl[None]);eb[j]=np.linalg.norm(p2[0]-uv[idx][j])*r['fxs']
    return e,eb
S=[]
for f in sorted(glob.glob('out/*.pkl')):
    for r in pickle.load(open(f,'rb')):
        n=len(r['cid']);c=np.array(r['cxy']);fx=r['fxs'];env=ENV.get(r['fid'].split('-')[1],r['fid'].split('-')[1])
        al=np.arange(n);ch=resid(r,(r['V']['chain']-c)/fx,al)
        if ch is None:continue
        okA=r['ok']['aff'].copy();okA[0]=True;okF=okA&r['fb'];okF[0]=True;okT=r['ok']['trans'].copy();okT[0]=True
        # variants: obs set + positions
        for nm,pos,sel in (('aff_keep',r['V']['aff'],okA),('aff_fb_keep',r['V']['aff'],okF),('trans_keep',r['V']['trans'],okT),
                           ('aff_hyb',np.where(okA[:,None],r['V']['aff'],r['V']['chain']),np.ones(n,bool)),
                           ('aff_fb_hyb',np.where(okF[:,None],r['V']['aff'],r['V']['chain']),np.ones(n,bool))):
            idx=np.where(sel)[0]
            if len(idx)<3:continue
            v=resid(r,(pos-c)/fx,idx)
            if v is None:continue
            # chain reference on same observations: chain e (triangulated with ALL chain obs) restricted
            for d,(ev,ec) in (('A',(v[0],ch[0][idx])),('B',(v[1],ch[1][idx]))):
                S.append((env,d,nm,ev,ec,n,len(idx)))
        S.append((env,'A','chain',ch[0],ch[0],n,n));S.append((env,'B','chain',ch[1],ch[1],n,n))
def mad(x):return 1.4826*np.median(np.abs(x-np.median(x)))
print('def A = self-triangulated (d1 label); B = leave-one-out. chainSame = chain residual on identical observations. kept = obs retained')
print('env def variant n median MAD >2px | chainSame: MAD >2px | MADred% | kept%')
for env in ('ALL','room','forest','warehouse'):
  for d in 'AB':
    for nm in ('chain','trans_keep','aff_keep','aff_fb_keep','aff_hyb','aff_fb_hyb'):
        L=[s for s in S if (env=='ALL' or s[0]==env) and s[1]==d and s[2]==nm]
        if not L:continue
        ev=np.concatenate([s[3] for s in L]);ec=np.concatenate([s[4] for s in L]);m=~np.isnan(ev)&~np.isnan(ec);ev=ev[m];ec=ec[m]
        kept=sum(s[6] for s in L)/sum(s[5] for s in L)
        print(f'{env:9s}{d} {nm:12s} n={len(ev):6d} med={np.median(ev):.3f} MAD={mad(ev):.3f} >2={100*np.mean(ev>2):4.1f}% | chainSame MAD={mad(ec):.3f} >2={100*np.mean(ec>2):4.1f}% | red={100*(1-mad(ev)/mad(ec)):4.0f}% kept={100*kept:3.0f}%')
