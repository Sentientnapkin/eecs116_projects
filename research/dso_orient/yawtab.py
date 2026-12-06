"""yawtab.py : yaw/rot error table at 30/60 s. rows: sf80 (estimate.tum rep0), tags given. groups room/w13/rest26"""
import sys,json,numpy as np,glob,dso
F=json.load(open(dso.R_+'c0_ceiling/flights.json'))
def err_R(f,R): return dso.yaw_err(f,R)
def sf80(f):
    E=np.loadtxt(dso.est_path(f))[:,1:8]; return np.array([dso.q2R(q) for q in E[:,3:7]])
def table(name,getR):
    out={}
    for g in ('w13','rest26','room'):
        ye30=[];ye60=[];re30=[];re60=[]
        for f in F[g]:
            R=getR(f)
            if R is None: continue
            re,ye=err_R(f,R); n=len(re)
            ye30.append(abs(ye[min(600,n-1)])); ye60.append(abs(ye[min(1199,n-1)])); re30.append(re[min(600,n-1)]); re60.append(re[min(1199,n-1)])
        if ye30: out[g]=(len(ye30),np.degrees(np.median(ye30)),np.degrees(np.mean(ye30)),np.degrees(np.median(ye60)),np.degrees(np.mean(ye60)),np.degrees(np.median(re60)))
    print(name); [print('  %-7s n=%2d yaw30 med %.2f mean %.2f | yaw60 med %.2f mean %.2f | rot60 med %.2f'%((g,)+v)) for g,v in out.items()]
if __name__=='__main__':
    table('sf80 (rep0)',sf80)
    for t in sys.argv[1:]:
        def g(f,t=t):
            try: return np.load(dso.R_+f'dso_orient/out/{t}/{f}.npz')['R']
            except Exception: return None
        table(t,g)
