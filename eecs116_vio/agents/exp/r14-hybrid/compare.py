"""Rank the 9 calibration submissions on the hybrid real_rig set vs the server's real-13 means."""
import json, glob, statistics as st
from pathlib import Path
SERVER = {"base": 0.615, "r10": 0.657, "s1b149": 0.670, "vsc": 0.687, "g5": 0.818, "r1": 0.888, "fsp10": 1.011,
          "govb56": 1.345, "tg7": 1.631}
def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
    for k, i in enumerate(o): r[i] = k
    return r
def spearman(a, b):
    ra, rb = ranks(a), ranks(b); n = len(a)
    return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))
rows = {}
for t in SERVER:
    f = glob.glob(str(Path.home() / f"r14cal/{t}/report-*/report.json"))
    if not f: continue
    eps = json.load(open(f[0]))["episodes"]
    rows[t] = {e["name"] if "name" in e else e["hash"]: e["metrics"]["ate_rmse"] for e in eps}
names = sorted(set.intersection(*(set(v) for v in rows.values()))) if rows else []
print(f"{len(rows)} submissions x {len(names)} common episodes")
def sub(pred):
    ts = [t for t in rows]; loc = [st.mean(rows[t][n] for n in names if pred(n)) for t in ts]
    return ts, loc
ts, loc = sub(lambda n: True)
print(f"{'tag':8s} {'server':>7s} {'hybrid':>7s}")
for t, l in sorted(zip(ts, loc), key=lambda x: SERVER[x[0]]): print(f"{t:8s} {SERVER[t]:7.3f} {l:7.3f}")
print("Spearman (all):", round(spearman([SERVER[t] for t in ts], loc), 3))
