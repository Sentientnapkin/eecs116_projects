import json,sys,statistics as st,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum')
import importlib.util
sp=importlib.util.spec_from_file_location('sl','/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/score_live.py')
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): sl=importlib.util.module_from_spec(sp); sp.loader.exec_module(sl)
pool=sys.argv[1]; W={'room':.5,'warehouse':.25,'forest':.25}
print('%-16s %6s %6s  R/W/F  maxM p95M(flight peaks) gain'%('name','plain','wtd'))
for n in sys.argv[2:]:
    pl=[];wt=[];m={k:[] for k in W};pk=[];ok=True
    for r in range(3):
        try: R=[x for x in json.load(open(f'/data/backups/rganapa/Sebastian/gen3/evals/fa_{n}_r{r}__{pool}.json')) if x.get('ate') is not None]
        except Exception: ok=False;break
        c={k:st.mean(x['ate'] for x in R if x['setting_class']==k) for k in W}
        pl.append(st.mean(x['ate'] for x in R)); wt.append(sum(W[k]*c[k] for k in W)); [m[k].append(c[k]) for k in W]
        pk+= [x['peak'] or 0 for x in R]
    if not ok: continue
    mx=max(pk)
    print('%-16s %.4f %.4f  %.3f/%.3f/%.3f  %.2f %.2f  %.2f'%(n,st.mean(pl),st.mean(wt),*(st.mean(m[k]) for k in ('room','warehouse','forest')) ,mx/1e6,np.percentile(pk,95)/1e6,sl.gain(mx*0.95,st.mean(pl)*0.733)))
