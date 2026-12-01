"""wscore.py NAME [NAME...] [--pool val90|v3val]: plain and server-weighted (0.5 room / 0.25 warehouse / 0.25 forest) mean ATE
from gen3/evals/NAME__POOL.json; with several names, also the 3-rep mean (names joined by '+')."""
import json,sys,statistics as st
pool='val90'
if '--pool' in sys.argv: pool=sys.argv[sys.argv.index('--pool')+1]
args=[a for a in sys.argv[1:] if not a.startswith('--') and a!=pool]
W={'room':.5,'warehouse':.25,'forest':.25}
def load(n):
    return [r for r in json.load(open(f'/data/backups/rganapa/Sebastian/gen3/evals/{n}__{pool}.json')) if r.get('ate') is not None]
def score(R):
    c={k:[r['ate'] for r in R if r.get('setting_class')==k] for k in W}
    m={k:st.mean(v) for k,v in c.items() if v}
    return st.mean(r['ate'] for r in R), sum(W[k]*m[k] for k in m)/sum(W[k] for k in m), m, max((r.get('peak') or 0) for r in R)
import os
for spec in args:
    names=[n for n in spec.split('+') if os.path.exists(f'/data/backups/rganapa/Sebastian/gen3/evals/{n}__{pool}.json')]
    if not names: continue
    s=[score(load(n)) for n in names]
    pl=st.mean(x[0] for x in s); wt=st.mean(x[1] for x in s); pk=max(x[3] for x in s)
    m={k:round(st.mean(x[2][k] for x in s),3) for k in s[0][2]}
    print(f'{spec[:60]:60s} n_rep={len(s)} plain {pl:.4f}  weighted {wt:.4f}  R/W/F {m.get("room")}/{m.get("warehouse")}/{m.get("forest")}  peak {pk/1e6:.2f}M')
