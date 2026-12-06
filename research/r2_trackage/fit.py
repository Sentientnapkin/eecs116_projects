import numpy as np,glob,sys
P='/data/backups/rganapa/Sebastian/eecs116_projects/research/d1_pixunc/data/'
for s in ('tp96','val90'):
    K=[];E=[];N=[]
    for f in glob.glob(P+s+'/*.npz'):
        z=np.load(f);
        if len(z['e'])==0: continue
        fe=z['f'];K.append(fe[:,0]);N.append(fe[:,1]);E.append(z['e'])
    K=np.concatenate(K);E=np.concatenate(E);N=np.concatenate(N)
    print(s,len(E),'e mean',E.mean(),'median',np.median(E))
    m=E<4   # robust: as in label keep<4
    for name,mask in (('all',np.ones(len(E),bool)),('e<4',m)):
        print(' ',name)
        for k in range(0,12):
            sel=mask&(K==k)
            if sel.sum()>50: print('   k=%d n=%d rms=%.3f med=%.3f mad-sig=%.3f'%(k,sel.sum(),np.sqrt((E[sel]**2).mean()),np.median(E[sel]),1.4826*np.median(E[sel])))
        # fit e^2 = s0^2 + k q  (per-axis variance = e^2/2 for 2D norm)
        ks=np.arange(0,10);v=np.array([(E[mask&(K==k)]**2).mean()/2 for k in ks]);n=np.array([(mask&(K==k)).sum() for k in ks])
        A=np.c_[np.ones(len(ks)),ks];W=np.sqrt(n)
        c=np.linalg.lstsq(A*W[:,None],v*W,rcond=None)[0];print('   per-axis var fit s0^2=%.4f q=%.4f -> s0=%.3f'%(c[0],c[1],np.sqrt(max(c[0],0))))
print('--- robust median fit, sigma_axis=med/1.1774, k=1..7, k>=1')
for s in ('tp96','val90'):
    K=[];E=[]
    for f in glob.glob(P+s+'/*.npz'):
        z=np.load(f)
        if len(z['e']):K.append(z['f'][:,0]);E.append(z['e'])
    K=np.concatenate(K);E=np.concatenate(E);ks=np.arange(1,8)
    v=np.array([(np.median(E[K==k])/1.1774)**2 for k in ks]);n=np.array([(K==k).sum() for k in ks])
    A=np.c_[np.ones(7),ks];W=np.sqrt(n);c=np.linalg.lstsq(A*W[:,None],v*W,rcond=None)[0]
    print(s,'s0^2=%.4f q=%.4f'%tuple(c),'s0=%.3f'%np.sqrt(c[0]),'sigma(k)=',np.round(np.sqrt(c[0]+c[1]*ks),3))
