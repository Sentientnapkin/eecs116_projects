"""python cmp.py POOL BASE_SPEC CAND_SPEC  (specs: names joined by +): plain/weighted/R/W/F, top10-RPE ATE, max & p95-of-flight-p95 fuel"""
import json,sys,statistics as st
pool,b,c=sys.argv[1:4]; G='/data/backups/rganapa/Sebastian/gen3/evals'
top=set(json.load(open(f'/data/backups/rganapa/Sebastian/eecs116_projects/research/p2b_rotation/top10_{pool}.json'))['top10'])
W={'room':.5,'warehouse':.25,'forest':.25}
def one(n):
    R=[r for r in json.load(open(f'{G}/{n}__{pool}.json')) if r.get('ate') is not None]
    m={k:st.mean([r['ate'] for r in R if r['setting_class']==k]) for k in W}
    t=[r['ate'] for r in R if r['id'] in top]
    return dict(plain=st.mean(r['ate'] for r in R),w=sum(W[k]*m[k] for k in W),R=m['room'],W=m['warehouse'],F=m['forest'],top=st.mean(t),peak=max(r['peak'] for r in R)/1e6)
def spec(s):
    L=[one(n) for n in s.split('+')]; return {k:st.mean(x[k] for x in L) if k!='peak' else max(x[k] for x in L) for k in L[0]}
A,B=spec(b),spec(c)
print(f'{"":8s}'+''.join(f'{k:>9s}' for k in A))
print(f'{"base":8s}'+''.join(f'{A[k]:9.4f}' for k in A)); print(f'{"cand":8s}'+''.join(f'{B[k]:9.4f}' for k in A)); print(f'{"delta":8s}'+''.join(f'{B[k]-A[k]:+9.4f}' for k in A))
