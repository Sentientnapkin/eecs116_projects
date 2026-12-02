"""sweep.py NF MAXF cfg... : each cfg 'k=v,k=v' -> subprocess dso.py per flight (tag sw_<hash>); then prints stats. env GRP (w13|rest26|room)"""
import sys,os,json,subprocess,hashlib,numpy as np,time
import dso
FL=json.load(open(dso.R_+'c0_ceiling/flights.json'))
PY='/data/backups/rganapa/Sebastian/venv-teacher/bin/python'
def tagof(c): return 'sw_'+hashlib.md5(c.encode()).hexdigest()[:8]
def stats(c,fls,maxf):
    out=[]
    for f in fls:
        p=dso.R_+f'dso_orient/out/{tagof(c)}/{f}.npz'
        if not os.path.exists(p): continue
        R=np.load(p)['R']; re,ye=dso.yaw_err(f,R); out.append((np.degrees(re),np.degrees(ye)))
    return out
if __name__=='__main__':
    nf=int(sys.argv[1]); maxf=sys.argv[2]; cfgs=sys.argv[3:]; grp=os.environ.get('GRP','w13'); fls=FL[grp][:nf]
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'); procs=[]
    for c in cfgs:
        for f in fls: procs.append(subprocess.Popen([PY,dso.R_+'dso_orient/dso.py',f,tagof(c),maxf]+[kv for kv in c.split(',') if kv],env=env,stdout=subprocess.DEVNULL,stderr=open(dso.R_+f'dso_orient/logs/sw_{tagof(c)}_{f}.err','w')))
    for p in procs: p.wait()
    for c in cfgs:
        o=stats(c,fls,maxf)
        if not o: print(c,'FAIL'); continue
        print('%-45s n=%d rot@end %.2f meanrot %.2f |yaw|@end %.2f'%(c,len(o),np.mean([x[0][-1] for x in o]),np.mean([x[0][100:].mean() for x in o]),np.mean([abs(x[1][-1]) for x in o])),[round(x[0][-1],1) for x in o],flush=True)
