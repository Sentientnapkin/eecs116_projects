import numpy as np,glob,sys,os
D=sys.argv[1]
names={1:'imu',2:'lc_step',3:'pyr',4:'vvp_fin',5:'vvp_col',6:'KLT',7:'edgeTrk',8:'msckf_oth',9:'clone/rec',10:'rm_clone',11:'detect',12:'lines',13:'map',14:'netstep',15:'write',20:'QR',21:'EKFupd',99:'other',0:'pre'}
rows=[]
for f in sorted(glob.glob(D+'/*.npz')):
    z=np.load(f); seg=z['seg']; tot=z['tot']
    for i in range(len(tot)): rows.append((tot[i],os.path.basename(f)[:-4],i,seg[i]))
tot=np.array([r[0] for r in rows]); print('frames',len(tot),'max %.2fM p99.9 %.2fM p99 %.2fM p95 %.2fM median %.2fM'%(tot.max()/1e6,*(np.percentile(tot,[99.9,99,95,50])/1e6)))
S=np.array([r[3] for r in rows]); ids=[i for i in names if S[:,i].sum()>0]
print('mean per frame by phase (K), all | top20 frames | frames>5M | frames 4-5M')
o=np.argsort(-tot); top=o[:20]
for lab,sel in (('all',slice(None)),):pass
def line(i,sel): return S[sel,i].mean()/1e3
for i in ids:
    print('%-10s %7.0f %7.0f %7.0f %7.0f'%(names[i],line(i,slice(None)),line(i,top),line(i,tot>5e6) if (tot>5e6).any() else 0,line(i,(tot>4e6)&(tot<5e6)) ))
print('count >5M',(tot>5e6).sum(),'>4.6M',(tot>4.6e6).sum(),'>4.3M',(tot>4.3e6).sum(),'>4M',(tot>4e6).sum())
print('top20:')
for k in top: 
    t,n,fr,s=rows[k]; print('%.2fM %s f%d '%(t/1e6,n,fr)+' '.join('%s=%.0f'%(names[i],s[i]/1e3) for i in ids if s[i]>100e3))
V=np.array([np.load(f)['vals'] for f in sorted(glob.glob(D+'/*.npz'))],dtype=object)
V=np.concatenate([np.load(f)['vals'] for f in sorted(glob.glob(D+'/*.npz'))])
rows_=V[:,45]; fsc=V[:,46]
print('rows distribution: pct50/90/99/max',np.percentile(rows_,[50,90,99,100]))
q=S[:,20]+S[:,21]
m=rows_>0; c=np.polyfit(rows_[m],q[m],1); print('QR+EKF fuel ~ %.0f*rows + %.0f'%(c[0],c[1]))
print('top20: rows',rows_[top],'fsc',fsc[top],'nb',V[top,39],'used',V[top,43],'nlost',V[top,47],'ncl',V[top,48])
for lo,hi in ((0,1),(1,100),(100,200),(200,300),(300,400),(400,600),(600,9999)):
    s_=(rows_>=lo)&(rows_<hi); 
    if s_.any(): print('rows %d-%d n=%d  mean frame %.2fM'%(lo,hi,s_.sum(),tot[s_].mean()/1e6))
print('fraction of frames with fsc==0 (clone frames) among >4.5M',(fsc[tot>4.5e6]==0).mean(),' overall',(fsc==0).mean())
print('rows bucket: n, QR K, EKF K, MSCKF total K, frame mean/max M')
for lo in range(0,64,6):
    s_=(rows_>=lo)&(rows_<lo+6)
    if s_.any(): print(lo,s_.sum(),'%.0f %.0f %.0f %.2f %.2f'%(S[s_,20].mean()/1e3,S[s_,21].mean()/1e3,(S[s_,20]+S[s_,21]).mean()/1e3,tot[s_].mean()/1e6,tot[s_].max()/1e6))
nb=V[:,39]
print('nb vs QR: ',[(k,round(S[nb==k,20].mean()/1e3)) for k in range(1,10) if (nb==k).any()])
print('frames>4.6M: with cloned',(fsc[tot>4.6e6]==0).mean(),'mean gov_used',V[tot>4.6e6,43].mean())
