import sys,glob,numpy as np,os,json
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
RD='/data/backups/rganapa/Sebastian/eecs116_projects/research/';R=RD+'snace_residual_motion/dataset/'
rows=[]
for fid in sorted(os.listdir(RD+'forensics/d3v3')):
    L=glob.glob(RD+'forensics/d3v3/'+fid+'/report-solution/logs/*/')
    if not L:continue
    ep=read_episode(R+'val90_pool/%s.zip'%fid);g=ep.ground_truth_state()
    est=np.loadtxt(L[0]+'estimate.tum');n=min(len(g),len(est));t=est[:n,0]-est[0,0];e=est[:n,1:4]-g[:n,:3]
    se=(e**2).sum(1);tot=se.sum()
    r=dict(id=fid,env=fid[7:9],st=ep.meta['flight']['start'][:3],ate=np.sqrt(se.mean()))
    for T in(1.5,3,10):
        k=np.searchsorted(t,T);off=e[k]
        # (a) ATE^2 share from the first T s; (b) ATE^2 share of constant offset e(T) carried over the remainder; 
        r['sh%g'%T]=se[:k].sum()/tot
        r['off%g'%T]=(np.linalg.norm(off)**2*(n-k))/tot  # share of total sq err equivalent to carrying e(T) forever
        r['after_rm%g'%T]=np.sqrt(((e[k:]-off)**2).sum(1).mean()); r['after_raw%g'%T]=np.sqrt(se[k:].mean())
    r['pk']=float(np.linalg.norm(e[:np.searchsorted(t,3)],axis=1).max())
    r['pe10']=float(np.sqrt(se[:np.searchsorted(t,10)].mean()))
    rows.append(r)
json.dump(rows,open('attr.json','w'),default=float)
for env in('ro','fo','wa'):
  for st in('hov','mid'):
    r=[x for x in rows if x['env']==env and x['st']==st]
    m=lambda k:np.mean([x[k] for x in r])
    print(env,st,len(r),'ATE %.3f'%m('ate'),'| sh(first 1.5/3/10 s of sq err) %.3f %.3f %.3f'%(m('sh1.5'),m('sh3'),m('sh10')),'| ATE(t>3) raw %.3f offset-removed %.3f'%(m('after_raw3'),m('after_rm3')),'| t>10 raw %.3f rm %.3f'%(m('after_raw10'),m('after_rm10')),'| max err in 0-3s %.2f'%m('pk'))
ro=[x for x in rows if x['env']=='ro'];a=np.array([x['ate'] for x in ro])
for k in('pk','pe10','sh3'):print('room corr ATE vs',k,np.corrcoef(a,[x[k] for x in ro])[0,1].round(2))
