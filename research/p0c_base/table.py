import json,sys,statistics as st
sys.path.insert(0,'..'); sys.path.insert(0,'../final_accum')
import numpy as np
from score_live import gain
W={'room':.5,'warehouse':.25,'forest':.25}
pool=sys.argv[1] if len(sys.argv)>1 else 'val90'
names=sys.argv[2:] 
def row(b,g):
    pl=[];wt=[];m={k:[] for k in W};mx=[];p95=[]
    for k in range(3):
        try:R=[r for r in json.load(open(f'/data/backups/rganapa/Sebastian/gen3/evals/fa_p0c_{b}_g{g}_r{k}__{pool}.json')) if r.get('ate') is not None]
        except Exception: continue
        c={q:st.mean([r['ate'] for r in R if r.get('setting_class')==q]) for q in W}
        pl.append(st.mean(r['ate'] for r in R)); wt.append(sum(W[q]*c[q] for q in W)/1.0)
        for q in W:m[q].append(c[q])
        pk=[r.get('peak') or 0 for r in R]; mx.append(max(pk)); p95.append(float(np.percentile(pk,95)))
    if not pl: return
    a=st.mean(pl); pm=max(mx)
    print(f'{b} g{g}e6 n={len(pl)} plain {a:.4f} wtd {st.mean(wt):.4f} R/W/F {st.mean(m["room"]):.3f}/{st.mean(m["warehouse"]):.3f}/{st.mean(m["forest"]):.3f} max {pm/1e6:.2f}M p95 {st.mean(p95)/1e6:.2f}M score {gain(pm*0.95,a*0.733):.3f}')
for b in 'ABC':
    for g in (5,6,7,9): row(b,g)
