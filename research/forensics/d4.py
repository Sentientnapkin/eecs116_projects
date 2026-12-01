import sys,json,glob,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/forensics')
from viobench.tools.datasets.storage import read_episode
from d1 import quat
from scipy.stats import spearmanr
R='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
F=R+'snace_residual_motion/integration/factor_runs/'
import os
def tum(fid,arm):
    return np.loadtxt(glob.glob(F+'%s/scores/%s-*/%s/report/logs/*/estimate.tum'%(fid,arm,fid))[0])
def parse(fid):
    f=glob.glob(R+'forensics/d4v3/%s/report-solution/logs/*/stderr.txt'%fid)[0]
    rows=[];trk={}
    for l in open(f):
        if l.startswith('DS_ROW'):
            v=l.split();rows.append([float(x) for x in v[1:]])
        elif l.startswith('DS_TRACK'):
            v=l.split();fr=int(v[1]);trk.setdefault(fr,[]).append(float(v[4]))
    rows=np.array(rows)
    fr=rows[:,0].astype(int);t=rows[:,2]
    age=np.array([np.mean(trk[k]) if k in trk else 0 for k in fr])
    used=rows[:,31]  # tokens shifted by 1 (no tag): idx31 = win_used
    return dict(t=t,used=used,age=age,pm_p=np.linalg.norm(rows[:,42:45],axis=1),pm_v=np.linalg.norm(rows[:,45:48],axis=1),live=rows[:,41])
def events(fid):
    f=glob.glob(F+'%s/scores/cnn-*/%s/report/logs/*/stderr.txt'%(fid,fid))[0]
    ev={}
    for l in open(f):
        if l.startswith('EVENT'):
            a=l.split();ev[int(a[1])]=int(a[2])
    return ev
def one(fid):
    ep=read_episode(R+'snace_residual_motion/dataset/../../../../gen3/out/keep/%s.zip'%fid) if False else read_episode(os.path.realpath(F+'%s/pool/%s.zip'%(fid,fid)))
    g=ep.ground_truth_state();T=ep.frame_times
    off=tum(fid,'off');cnn=tum(fid,'cnn');n=len(g)
    po,pc,pg=off[:n,1:4],cnn[:n,1:4],g[:,:3]
    Rg=quat(g[:,3:7])
    eo,ec=po-pg,pc-pg
    out=dict(id=fid,env=fid[7:9],ate_off=float(np.sqrt((eo**2).sum(1).mean())),ate_cnn=float(np.sqrt((ec**2).sum(1).mean())))
    # per second
    sec=((T-T[0])//1).astype(int);ns=sec.max()+1
    d2=(ec**2).sum(1)-(eo**2).sum(1)
    dsec=np.array([d2[sec==s].mean() for s in range(ns)])           # signed squared-error delta per second
    u=pc-po;ui=np.array([np.linalg.norm(u[sec==s][-1]-u[sec==s-1][-1]) if s>0 else np.linalg.norm(u[sec==s][-1]) for s in range(ns)])  # per-second intervention magnitude
    r=parse(fid);ev=events(fid)
    def per_sec_ds(vals,tt):
        return np.array([vals[(tt-T[0]>=s)&(tt-T[0]<s+1)].mean() if ((tt-T[0]>=s)&(tt-T[0]<s+1)).any() else np.nan for s in range(ns)])
    used=per_sec_ds(r['used'],r['t']);age=per_sec_ds(r['age'],r['t']);pm=per_sec_ds(r['pm_p'],r['t']);pv=per_sec_ds(r['pm_v'],r['t'])
    acc=np.zeros(ns)
    for fr,st in ev.items():
        s=int((T[min(fr,n-1)]-T[0])//1)
        if st==2:acc[min(s,ns-1)]+=1
    out['acc_events']=int(acc.sum())
    ok=np.isfinite(used)
    def sp(a,b):
        m=ok&np.isfinite(a)&np.isfinite(b)
        return float(spearmanr(a[m],b[m])[0]) if m.sum()>5 and np.std(a[m])>0 and np.std(b[m])>0 else np.nan
    for nm,x in [('used',used),('age',age),('pm_pos_sd',pm),('pm_vel_sd',pv),('acc',acc)]:
        out['sp_dsq_'+nm]=sp(dsec,x);out['sp_int_'+nm]=sp(ui,x)
    # concentration of per-second squared intervention and |delta|
    q=np.sort(ui**2)[::-1];k=max(1,int(round(0.1*ns)));out['top10_share_int']=float(q[:k].sum()/q.sum())
    q=np.sort(np.abs(dsec))[::-1];out['top10_share_dsq']=float(q[:k].sum()/q.sum());
    # cumulative: fraction of total (sum dsec) from top-5 seconds
    out['dsq_total']=float(dsec.sum());out['dsq_top5_signed']=float(np.sort(dsec)[::-1][:5].sum()) ;out['dsq_bottom5_signed']=float(np.sort(dsec)[:5].sum())
    out['frac_sec_cnn_better']=float((dsec<0).mean())
    out['dsec']=dsec.tolist();out['ui']=ui.tolist()
    # displacement decomposition at 1/5/10 s, body frame of GT at window start
    dec={}
    for h in [1,5,10]:
        H=int(round(h*20))
        for nm,p in [('off',po),('cnn',pc)]:
            E=[];D=[];DG=[]
            for s in range(0,n-H,H):
                d=p[s+H]-p[s];dg=pg[s+H]-pg[s];e=Rg[s].T@(d-dg)
                E.append(e);D.append(Rg[s].T@d);DG.append(Rg[s].T@dg)
            E,D,DG=map(np.array,(E,D,DG))
            m=E.mean(0);dec['%s_%d'%(nm,h)]=dict(n=len(E),mse=float((E**2).sum(1).mean()),bias2=float((m**2).sum()),var=float(((E-m)**2).sum(1).mean()),
                 scale_ls=float((D*DG).sum()/(DG**2).sum()),norm_ratio=float(np.linalg.norm(D,axis=1).mean()/np.linalg.norm(DG,axis=1).mean()),
                 gtn=float(np.linalg.norm(DG,axis=1).mean()),sumE=E.sum(0).tolist(),sumDG2=float((DG**2).sum()),sumDDG=float((D*DG).sum()),sumD2=float((D**2).sum()))
    out['dec']=dec
    return out
if __name__=='__main__':
    ids=sorted(os.listdir(F));res=[one(i) for i in ids]
    json.dump(res,open('/data/backups/rganapa/Sebastian/eecs116_projects/research/forensics/d4.json','w'))
    for e in ['fo','ro','wa']:
        r=[x for x in res if x['env']==e];print(e,np.mean([x['ate_off'] for x in r]),np.mean([x['ate_cnn'] for x in r]))
    w=[x for x in res if x['id']=='s3v3va-wa-9300313'][0];print({k:v for k,v in w.items() if k not in('dsec','ui','dec')})
