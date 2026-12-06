import sys,glob,re,json,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro'); sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from ekf import q2R,Log
from viobench.tools.datasets.storage import read_episode
G='/data/backups/rganapa/Sebastian/gen3/evals/'; P0='/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf/'
tag=sys.argv[1] if len(sys.argv)>1 else 'po_m0obs'
A={r[0]:r[1:] for r in json.load(open(P0+'trackb/c/anchors.json'))}
res={}
for p in glob.glob(G+tag+'/pool91/**/stderr.txt',recursive=True):
    fid=re.search(r'(s3v3va-\w+-\w+)',p).group(1)
    MU=[(int(l.split()[1]),int(l.split()[3]),float(l.split()[5]),float(l.split()[7])) for l in open(p) if l.startswith('MU ')]
    if not MU: continue
    E=np.loadtxt(p.replace('stderr.txt','estimate.tum'))[:,1:8]
    e=read_episode(glob.glob(P0+'pool91/'+fid+'.zip')[0],frames='none'); gt=e.ground_truth; tg=gt[:,0]
    from viobench.tools.geometry import interpolate_poses,poses_to_matrices
    ft=e.frame_times; Tb=poses_to_matrices(interpolate_poses(tg,gt[:,1:8],np.clip(ft,tg[0],tg[-1])))[:,:3,:3]; Rbc=np.asarray(e.T_body_camera)[:3,:3]; Rc=Tb@Rbc
    Rg=lambda k: Rc[0].T@Rc[k]
    a0=e.imu[:20,1:4].mean(0)@Rbc; u=a0/np.linalg.norm(a0)
    out=[]
    for k,rows,ry,sy in MU:
        if k>=len(E): continue
        ey=u@Log(q2R(E[k,3:7])@Rg(k).T); out.append((k,rows,ry,sy,-ey))
    res[fid]=np.array(out)
for g in ('-ro-','-wa-','-fo-'):
    v=[res[f] for f in res if g in f and A.get(f,[None])[1] is not None]
    allr=np.concatenate([x[x[:,3]<=0.02] for x in v if len(x)]) if v else np.zeros((0,5))
    print(g,'n flights',len(v),'MU rows used',len(allr),'meas error (ry-true corr) median|.| %.1f mrad, std %.1f mrad; median sy %.1f mrad; median |needed corr| %.1f mrad'%(np.median(np.abs(allr[:,2]-allr[:,4]))*1e3,np.std(allr[:,2]-allr[:,4])*1e3,np.median(allr[:,3])*1e3,np.median(np.abs(allr[:,4]))*1e3))
    # by prom
