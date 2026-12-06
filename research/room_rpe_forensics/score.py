import json,glob,numpy as np,os,sys
G='/data/backups/rganapa/Sebastian/gen3/evals/'
hi=set(json.load(open('members.json'))['hi']);ctl=set(json.load(open('members.json'))['ctl'])
def rd(n):
    return {r['id']:r['ate'] for r in json.load(open(G+f'rf_{n}__pool_all.json')) if r['ate'] is not None}
cfgs=[l.split()[0] for l in open("configs.txt").read().split("\n")+open("configs3.txt").read().split("\n") if l.strip()]
base=None
print('%-9s %8s %8s %8s %8s  peakM  | paired dHi/dCtl/dV90'%('cfg','hi24','ctl10','v90rm','all'))
res={}
for c in cfgs:
    reps=[]
    for k in range(3):
        try: reps.append(rd(f'{c}_r{k}'))
        except Exception: pass
    if not reps: continue
    ids=sorted(set.intersection(*[set(r) for r in reps]))
    m={i:np.mean([r[i] for r in reps]) for i in ids}
    v90=[i for i in ids if i not in hi and i not in ctl]
    f=lambda S:np.mean([m[i] for i in ids if i in S])
    rec=dict(hi=f(hi),ctl=f(ctl),v90=np.mean([m[i] for i in v90]),all=np.mean(list(m.values())),m=m,nrep=len(reps))
    res[c]=rec
    if c=='base': base=rec
    d=''
    if base and c!='base': d='%+.3f %+.3f %+.3f'%(rec['hi']-base['hi'],rec['ctl']-base['ctl'],rec['v90']-base['v90'])
    print('%-9s %8.3f %8.3f %8.3f %8.3f  n=%d | %s'%(c,rec['hi'],rec['ctl'],rec['v90'],rec['all'],rec['nrep'],d))
json.dump({c:{k:v for k,v in r.items() if k!='m'} for c,r in res.items()},open('score.json','w'))
