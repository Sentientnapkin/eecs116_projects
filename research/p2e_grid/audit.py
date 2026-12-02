import json,glob,os,numpy as np,collections as C
R='/data/backups/rganapa/Sebastian/gen3/evals/p2e_aud/pool'
sel=json.load(open('../p0_forensics/selected.json'))
run=glob.glob(R+'/p2e_aud-*/')[0]
rows=[]
for fid,m in sel.items():
    fs=glob.glob(f'{run}/{fid}/report/logs/*/stderr.txt')
    if not fs: continue
    G=[];F=[]
    for l in open(fs[0]):
        if l[0]=='G' and l[1]==' ': G.append([float(x) for x in l.split()[1:]])
        elif l[0]=='F' and l[1]==' ': F.append([float(x) for x in l.split()[1:]])
    G=np.array(G);F=np.array(F)
    nal=G[:,1];ncell=G[:,2];b=G[:,4:16]
    occ=(b>0).sum(1)
    p=b/np.maximum(b.sum(1,keepdims=True),1);ent=-(p*np.log(p+1e-12)).sum(1)/np.log(12)
    mx=p.max(1)
    # MSCKF used features: 4x3 bucket coverage per 30-frame window
    bx=np.minimum((F[:,3]/80).astype(int),3);by=np.minimum((F[:,4]/80).astype(int),2);bk=by*4+bx
    cov=[];share=[]
    for w0 in range(0,int(G[-1,0]),30):
        sel_=(F[:,0]>=w0)&(F[:,0]<w0+30)
        if sel_.sum()>=4: cov.append(len(set(bk[sel_]))); share.append(np.bincount(bk[sel_],minlength=12).max()/sel_.sum())
    d=F[:,1]
    rows.append(dict(id=fid,env=m['setting_class'],grp=m['group'],ate=m['ate'],nal=nal.mean(),cell_ratio=(ncell/np.maximum(nal,1)).mean(),
      occ12=occ.mean(),ent=ent.mean(),maxshare=mx.mean(),empty_frames=(occ<10).mean(),
      nF=len(F),F_per_frame=len(F)/len(G),dmed=np.median(d),d_gt20=(d>20).mean(),d_gt10=(d>10).mean(),bl_med=np.median(F[:,2]),bl_lt5=(F[:,2]<0.5).mean(),
      fcov=np.mean(cov) if cov else np.nan,fshare=np.mean(share) if share else np.nan,nobs=np.mean(F[:,5])))
json.dump(rows,open('audit.json','w'),indent=0)
keys=['nal','cell_ratio','occ12','ent','maxshare','empty_frames','F_per_frame','dmed','d_gt20','d_gt10','bl_med','fcov','fshare','nobs']
def show(name,rs):
    print(f'{name:22s} n={len(rs):2d} ate={np.mean([r["ate"] for r in rs]):.2f} '+' '.join(f'{k}={np.nanmean([r[k] for r in rs]):.2f}' for k in keys))
print(' '.join(keys))
for env in ['forest','room','warehouse']:
    for g in ['worst','median']:
        rs=[r for r in rows if r['env']==env and r['grp']==g]
        if rs: show(f'{env}-{g}',rs)
