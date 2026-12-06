"""bench.py MODE(raw|learned) [enc.pt] TAG : v0 offline benchmark on the #4 938-revisit benchmark (22 val90 Room flights).
Keyframes = every 12th frame (filter .rvd dump), queries = keyframes q>=200 (same as r2_revisit/reloc_offline.py), candidates by filter pose
(<=4 nearest, dist<1+3sigma, fwd<45deg). Init = filter relative pose. GT only for scoring."""
import sys,json,struct,zipfile,glob,math,os,numpy as np,torch
from pathlib import Path
import sys; sys.path.insert(0,'../l2_direct_reloc')
from common import *; from align import *; from net import G
MODE='raw'; ENC=sys.argv[1]; DD=int(sys.argv[2]); TAG=sys.argv[3]; KD=int(os.environ.get('KD','6')); INITMODE=os.environ.get('INIT','filter')   # filter | gt10 (GT + random 10-25cm/5-10deg)
dev='cuda'; H=Path('/data/backups/rganapa/Sebastian/eecs116_projects/research'); RV=H/'r2_revisit'
W_,H_=80,60
tab=open(H/'paradigm_diag/stage1/data/or_tab.bin','rb').read(); nfl=struct.unpack('i',tab[:4])[0]
meta=json.load(open(H/'paradigm_diag/stage1/data/or_meta.json'))['flights']; ids=[f['id'] for f in meta]
def gt_frames(i):
    n,off=struct.unpack('ii',tab[4+32*i+24:4+32*i+32]); return np.frombuffer(tab,np.float32,n*16,4+32*nfl+4*off).reshape(n,16).astype(float)
enc=Raw().to(dev); gn=G(DD).to(dev); gn.load_state_dict(torch.load(ENC)); gn.eval(); rng=np.random.RandomState(0); rows=[]
for rf in sorted(glob.glob(str(RV/'data/*.rvd'))):
    fid=Path(rf).stem; gi=ids.index(fid); G=gt_frames(gi)
    z=zipfile.ZipFile(H/f'final_accum/pools/val90/{fid}.zip'); ep=json.loads(z.read(f'{fid}/episode.json'))['config']; cam=ep['camera']
    Tic=np.array(ep['imu']['T_imu_cam']).reshape(4,4); Rbc=Tic[:3,:3]; pbc=Tic[:3,3]
    fx,cx,cy=intr(W_,H_,cam['fx'],cam['cx'],cam['cy'])
    CL={};FT={};LINES=[]
    for ln in open(rf):
        t=ln.split()
        if t[1]=='CL': k=int(t[2]); v=np.array(t[3:],float); CL[k]=dict(p=v[:3],R=v[3:12].reshape(3,3),vp=v[12:15],vt=v[15:18])
        else:
            pf=np.array(t[2:5],float); n=int(t[5]); a=6; fr_l=[]
            for _ in range(n):
                fr=int(t[a]); v=np.array(t[a+1:a+15],float); a+=15; fr_l.append(fr)
                Xk=v[2:11].reshape(3,3).T@(pf-v[11:14]); FT.setdefault(fr,[]).append((v[:2],Xk))
            LINES.append((pf,fr_l))
    def gtcam(k):
        f=G[min(k,len(G)-1)]; Rg=q2m(f[3:7]); return Rg@Rbc,f[:3]+Rg@pbc
    def fcam(k): c=CL[k]; return c['R']@Rbc, c['p']+c['R']@pbc
    names=sorted([n for n in z.namelist() if n.endswith('.png')],key=lambda s:int(Path(s).stem))
    kfs=sorted(k for k in FT if k in CL); feats={};dep={};emb={};rawd={}
    for k in kfs:
        g=gray(z.read(names[k])); img=torch.from_numpy(small(g,W_,H_)).float()[None,None].to(dev)
        with torch.no_grad(): feats[k]=enc(img); emb[k]=gn(torch.from_numpy(small(g,64,48)).float()[None,None].to(dev))[0]
        r_=small(g,16,12).astype(np.float32).ravel(); r_-=r_.mean(); rawd[k]=torch.from_numpy(r_/(np.linalg.norm(r_)+1e-6)).to(dev)
        if os.environ.get('DEPTH','acc')=='acc':
            Rk_,pk_=fcam(k); pw=np.array([l[0] for l in LINES if any(abs(f_-k)<=72 for f_ in l[1])]).reshape(-1,3)
            Y=(pw-pk_)@Rk_; m=(Y[:,2]>0.3)&(Y[:,2]<15); Y=Y[m]
            u=(cam['fx']*Y[:,0]/Y[:,2]+cam['cx']+0.5)/(640/W_)-0.5; v=(cam['fx']*Y[:,1]/Y[:,2]+cam['cy']+0.5)/(640/W_)-0.5; zz=Y[:,2]
            m=(u>=0)&(u<W_)&(v>=0)&(v<H_); u,v,zz=u[m],v[m],zz[m]; m=np.ones(len(zz),bool)
        else:
            P=FT[k]; u=np.array([(cam['fx']*p[0][0]+cam['cx']+0.5)/(640/W_)-0.5 for p in P]); v=np.array([(cam['fx']*p[0][1]+cam['cy']+0.5)/(640/W_)-0.5 for p in P]); zz=np.array([p[1][2] for p in P]); m=zz>0.2
        inv,cf=densify(u[m],v[m],zz[m],H_,W_)
        if True: cf=cf*(cf>0.49)
        dep[k]=(torch.from_numpy(inv)[None,None].to(dev),torch.from_numpy(cf)[None,None].to(dev),int(m.sum()))
    for q in kfs:
        if q<200: continue
        Rq,pq=gtcam(q); true=[]
        for j in kfs:
            if j>q-200: continue
            Rj,pj=gtcam(j)
            if np.linalg.norm(pq-pj)<1.0 and Rq[:,2]@Rj[:,2]>math.cos(math.radians(45)): true.append(j)
        cq=CL[q]; cands=[]
        for j in kfs:
            if j>q-200 or dep[j][2]<8: continue
            cj=CL[j]; d=np.linalg.norm(cq['p']-cj['p']); sig=math.sqrt(cq['vp'].mean()+cj['vp'].mean())
            if d<1.0+3*sig and (cq['R']@Rbc)[:,2]@(cj['R']@Rbc)[:,2]>math.cos(math.radians(45)): cands.append((d,j))
        cands.sort(); cands=[j for _,j in cands[:4]]; fc=list(cands)
        gal=[j for j in kfs if j<=q-200 and dep[j][2]>=8]
        if gal:
            se=torch.stack([emb[j] for j in gal])@emb[q]; sr=torch.stack([rawd[j] for j in gal])@rawd[q]
            oe=[gal[i] for i in torch.argsort(-se)[:20].tolist()]; orr=[gal[i] for i in torch.argsort(-sr)[:20].tolist()]; cs={gal[i]:float(se[i]) for i in range(len(gal))}
        else: oe=[];orr=[];cs={}
        cands=list(dict.fromkeys(fc+oe[:KD]))
        row=dict(id=fid,q=q,true=true,fc=fc,oe=oe,orr=orr,cands=cands,cs={j:cs[j] for j in cands},ngal=len(gal),res=[])
        if cands:
            B=len(cands); Rs=[];ts=[];Rgs=[];tgs=[]
            Rqf,pqf=fcam(q)
            for j in cands:
                Rjf,pjf=fcam(j); Rr=Rqf.T@Rjf; tr=Rqf.T@(pjf-pqf)
                Rj,pj=gtcam(j); Rgt=Rq.T@Rj; tgt=Rq.T@(pj-pq); Rgs.append(Rgt);tgs.append(tgt)
                if INITMODE=='gt10':
                    d=rng.randn(3);d/=np.linalg.norm(d); tr=tgt+d*rng.uniform(.10,.25); a=rng.randn(3);a/=np.linalg.norm(a); th=math.radians(rng.uniform(5,10)); K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); Rr=(np.eye(3)+math.sin(th)*K+(1-math.cos(th))*K@K)@Rgt
                Rs.append(Rr);ts.append(tr)
            T=lambda x:torch.tensor(np.array(x),dtype=torch.float32,device=dev)
            Fk=torch.cat([feats[j] for j in cands]);Ik=torch.cat([dep[j][0] for j in cands]);Ck=torch.cat([dep[j][1] for j in cands]);Fq=feats[q].expand(B,-1,-1,-1)
            with torch.no_grad(): outs,info=align(Fk,Ik,Ck,Fq,fx,cx,cy,T(Rs),T(ts),lam=1e-2)
            Rp=outs[-1][0].cpu().numpy();tp=outs[-1][1].cpu().numpy()
            for i,j in enumerate(cands):
                R0,t0=Rs[i],ts[i]
                row['res'].append(dict(j=j,terr=float(np.linalg.norm(tp[i]-tgs[i])),rerr=rotang(Rp[i].T@Rgs[i]),terr0=float(np.linalg.norm(t0-tgs[i])),rerr0=rotang(R0.T@Rgs[i]),
                   cost=float(info['cost'][i]),cr=float(info['cost'][i]/max(1e-9,info['cost0'][i])),cover=float(info['cover'][i]),rms=float(info['rms'][i]),nv=float(info['nv'][i]),sig=float(math.sqrt(max(0,np.trace(np.linalg.pinv(info['Hess'][i].cpu().numpy().astype(np.float64))[:3,:3])))),
                   Rp=Rp[i].tolist(),tp=tp[i].tolist(),jtrue=j in true,cos=cs.get(j,0.0),infc=j in fc,rk=(oe.index(j) if j in oe else 99),gtdist=float(np.linalg.norm(pq-gtcam(j)[1])),shift=float(np.linalg.norm(tp[i]-t0)),rshift=rotang(Rp[i].T@R0)))
        rows.append(row)
    print(fid,len(rows),flush=True)
json.dump(rows,open(f'res/bench_{TAG}.json','w'),default=float)
open(f'res/bench_{TAG}.done','w').write('ok')
