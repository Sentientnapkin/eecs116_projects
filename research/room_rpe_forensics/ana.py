import sys,glob,json,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects')
from research import wasm_eval as W
G='/data/backups/rganapa/Sebastian/gen3/'
W20=20
COLS='frame wm live nlost govk govnb rows units nis dof nupd ngate kcalls kfail kerr kbound nonconv kiters kshift kshiftmax kerrsum att tri gate sp0 sp1 sp2 sv0 sv1 sv2 st0 st1 st2 bg0 bg1 bg2 bgsd'.split()
def qang(a,b): # angle of a^-1 b, quats xyzw
    ax,ay,az,aw=a.T;bx,by,bz,bw=b.T
    w=aw*bw+ax*bx+ay*by+az*bz
    return 2*np.arccos(np.clip(np.abs(w),0,1))
def qrel_vec(a,b): # rotation vector of a^-1 b (xyzw)
    ax,ay,az,aw=a.T;bx,by,bz,bw=b.T
    w=aw*bw+ax*bx+ay*by+az*bz
    x=aw*bx-ax*bw-ay*bz+az*by; y=aw*by+ax*bz-ay*bw-az*bx; z=aw*bz-ax*by+ay*bx-az*bw
    s=np.sign(w+1e-30)
    ang=2*np.arccos(np.clip(np.abs(w),0,1)); n=np.sqrt(x*x+y*y+z*z)+1e-15
    return (np.stack([x,y,z],1)*s[:,None]/n[:,None])*ang[:,None]
def load(evdir,ep,zdir):
    d=glob.glob(f'{evdir}/{ep}/report/logs/*/')[0]
    est=np.loadtxt(d+'estimate.tum')
    e=W.read_episode(f'{zdir}/{ep}.zip',frames='none'); gt=e.ground_truth_state()
    lines=[l.split()[1:] for l in open(d+'stderr.txt') if l.startswith('D ')]
    D=np.array(lines,float)
    return est,gt,D,e
def windows(est,gt,D,e):
    n=min(len(est),len(gt)); p=est[:n,1:4]; q=est[:n,4:8]; pg=gt[:n,:3]; qg=gt[:n,3:7]
    err=p-pg
    rows=[]
    for k in range(0,n-W20,W20//2):
        j=k+W20
        de=err[j]-err[k]; dg=pg[j]-pg[k]; dist=np.linalg.norm(dg)+1e-9; u=dg/dist
        par=de@u; perp=np.linalg.norm(de-par*u)
        # relative rotation error over window
        rr=qrel_vec(q[k:k+1],q[j:j+1])[0]-qrel_vec(qg[k:k+1],qg[j:j+1])[0]
        wr=np.linalg.norm(qrel_vec(qg[k:k+1],qg[j:j+1])[0])
        # position error expressed vs error of ang: yaw-ish rot err magnitude
        dd=D[max(k-1,0):j-1]
        r=dict(k=k,J=np.linalg.norm(de),par=par,perp=perp,dist=dist,rot_err=np.linalg.norm(rr),rot_gt=wr,
               wgt=float(np.linalg.norm(gt[k:j,10:13],axis=1).mean()),wgtmax=float(np.linalg.norm(gt[k:j,10:13],axis=1).max()),
               verr=float(np.linalg.norm(est[k:j,1:4]-pg[k:j]-err[k],axis=1).mean()*0) )
        for c,name in enumerate(COLS):
            if name in('frame',):continue
            r[name]=float(dd[:,c].mean()) if len(dd) else np.nan
        cnt=lambda a:float(dd[:,COLS.index(a)].sum())
        kc=max(cnt('kcalls'),1)
        r['kfail_rate']=cnt('kfail')/kc; r['nonconv_rate']=cnt('nonconv')/kc; r['kerr_rate']=cnt('kerr')/kc; r['kbound_rate']=cnt('kbound')/kc
        r['kshift_m']=cnt('kshift')/max(kc-cnt('kfail'),1); r['kit_m']=cnt('kiters')/kc
        r['gate_rate']=cnt('ngate')/max(cnt('nupd'),1); r['nis_m']=cnt('nis')/max(cnt('dof'),1)
        r['tri_rate']=cnt('tri')/max(cnt('att'),1); r['trigate_rate']=cnt('gate')/max(cnt('att'),1)
        r['live_min']=float(dd[:,COLS.index('live')].min()) if len(dd) else np.nan
        r['nlost_max']=float(dd[:,COLS.index('nlost')].max()) if len(dd) else np.nan
        r['nlost_end']=float(dd[-1,COLS.index('nlost')]) if len(dd) else np.nan
        r['att_sum']=cnt('att')
        r['posstd']=float(np.linalg.norm(dd[-1,[COLS.index('sp0'),COLS.index('sp1'),COLS.index('sp2')]])) if len(dd) else np.nan
        r['yawstd']=float(np.linalg.norm(dd[-1,[COLS.index('st0'),COLS.index('st1'),COLS.index('st2')]])) if len(dd) else np.nan
        r['exp']=e.meta.get('exposure_sampled_s',0) or 0
        rows.append(r)
    return rows
if __name__=='__main__':
    evroot,zdir,tag=sys.argv[1:4]
    allr=[];ate={}
    for d in sorted(glob.glob(evroot+'/*/')):
        ep=d.rstrip('/').split('/')[-1]
        try:
            est,gt,D,e=load(evroot,ep,zdir)
        except Exception as ex: print('skip',ep,ex);continue
        n=min(len(est),len(gt)); ate[ep]=float(np.sqrt(((est[:n,1:4]-gt[:n,:3])**2).sum(1).mean()))
        for r in windows(est,gt,D,e): r['ep']=ep; allr.append(r)
    json.dump(dict(rows=allr,ate=ate),open(f'ana_{tag}.json','w'))
    print(tag,len(ate),'flights',len(allr),'windows','mean ate',np.mean(list(ate.values())))
