import json, glob, hashlib, statistics as st
from pathlib import Path
from compare import SERVER, spearman
h2n = {}
for z in glob.glob(str(Path.home() / "data/hybrid_v2/real_rig/*.zip")):
    h = hashlib.sha1(open(z, "rb").read()).hexdigest(); h2n[h] = Path(z).stem
R = {}
for t in SERVER:
    eps = json.load(open(glob.glob(str(Path.home() / f"r14cal/{t}/report-*/report.json"))[0]))["episodes"]
    R[t] = {h2n.get(e["hash"], e["hash"][:8]): e["metrics"]["ate_rmse"] for e in eps}
names = sorted(R["base"])
ts = sorted(SERVER, key=SERVER.get)
print("median ATE:", {t: round(st.median(R[t].values()), 3) for t in ts})
print("Spearman of medians vs server:", round(spearman([SERVER[t] for t in ts], [st.median(R[t].values()) for t in ts]), 3))
for grp, f in [("deg", lambda n: n.endswith("_deg")), ("cln", lambda n: n.endswith("_cln")), ("TUM-VI", lambda n: n.startswith("tv_")), ("EuRoC", lambda n: n.startswith("eu_"))]:
    m = [st.median([R[t][n] for n in names if f(n)]) for t in ts]
    print(f"{grp:7s} medians", [round(x, 2) for x in m], " Spearman", round(spearman([SERVER[t] for t in ts], m), 3))
print("\nepisode               " + " ".join(f"{t:>7s}" for t in ts))
for n in names: print(f"{n:22s}" + " ".join(f"{R[t][n]:7.2f}" for t in ts))
