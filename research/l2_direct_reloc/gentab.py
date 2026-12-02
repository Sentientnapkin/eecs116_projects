"""gentab.py OP out.inc [sigma_scale]: accepted relocs from res/bench_v1_src.json at operating point OP(95|98) -> C table"""
import json,sys,numpy as np
OPS={'95':(0.2,0.07,0.4,0.5,0.06),'98':(0.5,0.04,0.4,0.3,0.1)}
cv,cs,rm,cr,sg=OPS[sys.argv[1]]; ST=float(sys.argv[3]) if len(sys.argv)>3 else 0.05; SR=0.026 if ST<1 else 1e3
ids=[f['id'] for f in json.load(open('../paradigm_diag/stage1/data/or_meta.json'))['flights']]
R=json.load(open('res/bench_v1_src.json')); out=[]; n=0; ok=0
for r in R:
    c=[x for x in r['res'] if x['cover']>0]
    if not c: continue
    b=min(c,key=lambda x:x['cost'])
    if b['cover']>=cv and b['cost']<=cs and b['rms']<=rm and b['cr']<=cr and b['sig']<=sg:
        Rp=np.array(b['Rp']).ravel();tp=b['tp']; n+=1; ok+=(b['terr']<.1 and b['rerr']<3)
        out.append('{%d,%d,%d,{%s},{%s},%g,%g},'%(ids.index(r['id']),r['q'],b['j'],','.join('%.7g'%x for x in Rp),','.join('%.7g'%x for x in tp),ST,SR))
open(sys.argv[2],'w').write('\n'.join(out)+'\n'); print(sys.argv[1],'records',n,'precision',ok/n)
