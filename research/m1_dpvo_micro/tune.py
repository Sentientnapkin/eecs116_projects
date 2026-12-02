import sys,json,subprocess,tempfile; sys.path.insert(0,'.')
from ekf import *
PY='/data/backups/rganapa/Sebastian/venv-teacher/bin/python'
def avail(): return [f for f in ALL if os.path.exists(M+f'dpvo_win/{f}.done')]
def worker(prmfile,outfile,rep,fl):
    prm=json.load(open(prmfile)); out={}
    for f in fl:
        try:
            est,st=run(f,rep,prm); G=gt(f); out[f]=dict(ate=ate(est,G),sim3=sim3(est,G),st={k:float(v) if not isinstance(v,str) else v for k,v in st.items() if k!='nis'})
            if prm.get('save'): np.save(prm['save']+f+f'_{rep}.npy',est)
        except Exception as e: out[f]=dict(ate=99.,sim3=99.,st=dict(err=str(e)))
    json.dump(out,open(outfile,'w'))
def evalprm(prm,fl=None,rep=0,nw=8):
    fl=fl or avail(); d=tempfile.mkdtemp(dir='/tmp'); pf=d+'/p.json'; json.dump(prm,open(pf,'w'))
    ps=[]
    for i in range(nw):
        sub=fl[i::nw]
        if sub: ps.append((subprocess.Popen([PY,M+'tune.py','w',pf,f'{d}/o{i}.json',str(rep),json.dumps(sub)]),f'{d}/o{i}.json'))
    r={}
    for p,o in ps: p.wait(); r.update(json.load(open(o)))
    return r
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='w': worker(sys.argv[2],sys.argv[3],int(sys.argv[4]),json.loads(sys.argv[5])); sys.exit()
    fl=avail(); base=json.load(open(M+'g38_scores.json'))['ate']
    print(len(fl),'flights; g38 mean(3rep)',np.mean([base[f] for f in fl]))
    for name,ch in [('base',{}),('L2',dict(L=2)),('L1',dict(L=1)),('L1 rts.01',dict(L=1,r_ts=0.01)),('L1 rt0 .005',dict(L=1,r_t0=0.005)),('L1 lsrw.003',dict(L=1,lsrw=0.003)),('L1 lsrw.03',dict(L=1,lsrw=0.03))]:
        prm=dict(DEF,**ch); r=evalprm(prm,fl); print(name,'ate',round(np.mean([v['ate'] for v in r.values()]),3),'sim3',round(np.mean([v['sim3'] for v in r.values()]),3),flush=True)
