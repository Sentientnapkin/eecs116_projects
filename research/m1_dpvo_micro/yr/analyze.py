import sys,glob,json; sys.path.insert(0,'..')
from lib import *
from ekf import q2R,Log
GE='/data/backups/rganapa/Sebastian/gen3/evals/'
def est(name,f):
    p=glob.glob(GE+f'{name}/pool61/*/{f}/report/logs/*/estimate.tum'); return np.loadtxt(p[0])[:,1:8] if p else None
def grav(f):
    I=np.loadtxt(C+f'data/{f}/imu.csv',delimiter=',')[:20,4:7]; Rbc=np.array(json.load(open(C+f'data/{f}/meta.json'))['T_body_cam'])[:3,:3]
    g=(I.mean(0))@Rbc; return g/np.linalg.norm(g)   # up direction (specific force) in cam0
def rot_err(E,G,up):
    ang=[];yaw=[]
    for k in range(0,len(E),10):
        d=q2R(G[k,3:7]).T@q2R(E[k,3:7])   # est relative to gt, in gt cam frame
        w=Log(d); ang.append(np.linalg.norm(w)); yaw.append(abs(w@(q2R(G[k,3:7]).T@up)))
    return np.degrees(np.mean(ang)),np.degrees(np.mean(yaw))
def load(name):
    out={}
    for f in ALL:
        a=[];ra=[];ry=[]
        for r in range(3):
            E=est(f'm1y_{name}_r{r}',f)
            if E is None: break
            G=gt(f); a.append(ate(E[:,:3],G)); x,y=rot_err(E,G,grav(f)); ra.append(x); ry.append(y)
        if len(a)==3: out[f]=(np.mean(a),np.mean(ra),np.mean(ry),a)
    return out
def table(names):
    base=json.load(open('../g38_scores.json'))['ate']; rows={}
    for n in names:
        d=load(n)
        if len(d)<61: print(n,'incomplete',len(d)); continue
        rows[n]=d
    return rows,base
if __name__=='__main__':
    names=sys.argv[1].split(',')
    rows,base=table(['null']+names if 'null' not in names else names)
    b0=load('null') if 'null' in rows else None
    ge=lambda gr:[f for f in FL[gr]]
    def line(n,d):
        s=f'{n:8s}'
        for gr in ('room','w13','rest26'):
            fs=FL[gr]; a=np.mean([d[f][0] for f in fs]); s+=f' | {gr} {a:.3f} ({100*(a/np.mean([base[f] for f in fs])-1):+.0f}%) rot {np.mean([d[f][1] for f in fs]):.2f} yaw {np.mean([d[f][2] for f in fs]):.2f}deg'
        return s
    for n,d in rows.items(): print(line(n,d))
    # held-out: even/odd split within Forest
    fo=FL['w13']+FL['rest26']; tune=set(fo[0::2]); held=set(fo[1::2])
    print('held-out (tune on even forest flights, test on odd): per config forest tune/held mean ATE vs g38')
    for n,d in rows.items():
        t=np.mean([d[f][0] for f in fo if f in tune]); h=np.mean([d[f][0] for f in fo if f in held])
        tb=np.mean([base[f] for f in fo if f in tune]); hb=np.mean([base[f] for f in fo if f in held])
        print(f'{n:8s} tune {t:.3f}/{tb:.3f}  held {h:.3f}/{hb:.3f}')
