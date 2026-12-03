import numpy as np
G2A,G3A,G4F=409,505,530
W=100
def cls(k,off):
    if G2A<=k<G3A: return (2,0)
    if G3A<=k<G4F: return (3,0)
    if k==G4F: return (4,0)
    return (1,min((k+off)//W,30))
def check(N,off):
    keys=[cls(k,off) for k in range(N)]
    order=sorted(range(N),key=lambda k:(keys[k],k))
    out={}
    for name,q in (("med",50),("p95",95),("p99",99)):
        r=q/100*(N-1); lo=int(np.floor(r)); hi=int(np.ceil(r))
        a,b=keys[order[lo]],keys[order[hi]]
        out[name]=(a,b, a==b or r==lo)
    return out
Ns=[531,579,590,682,783,802,968,1170,1314,1397,2332,2400,1200]
bad=[]
for N in range(531,2401):
    o=check(N,0)
    if o["p95"][0][0]!=2 or o["p95"][1][0]!=2 or o["p99"][0][0]!=3 or o["p99"][1][0]!=3: bad.append(N)
print("p95/p99 bad N:",bad[:20],len(bad))
for off in range(0,100):
    ok=all(check(N,off)["med"][2] for N in Ns)
    if ok:
        mins=[]
        print("off",off, [check(N,off)["med"][0] for N in Ns])
