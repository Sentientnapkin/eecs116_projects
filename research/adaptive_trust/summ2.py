import numpy as np,json,sys
sys.argv=['x','val90']
exec(open('summ.py').read().split("print(line('ref'")[0])
def ld(p,n): return load(p,n,'val90')[0]
for tag,base in (('n5',['n5','n5r1','n5r2']),('n4',['n4','n4r1','n4r2'])):
    refs=[ld('fa','ref'),ld('fa','ref_r1'),ld('fa','ref_r2')]
    ds=[];ro=[]
    for b,r in zip(base,refs):
        R=ld('at',b);ids=[i for i in R if i in r]
        ds.append(np.mean([R[i]-r[i] for i in ids]));ro.append(np.mean([R[i]-r[i] for i in ids if M.get(i,'')[:2]=='Ro']))
        print(tag,b,'mean',round(np.mean([R[i] for i in ids]),4),'ref',round(np.mean([r[i] for i in ids]),4),'d',round(ds[-1],4),'room d',round(ro[-1],4))
    print(tag,'avg d',round(np.mean(ds),4),'room',round(np.mean(ro),4))
