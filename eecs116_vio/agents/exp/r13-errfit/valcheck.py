"""Compare decode13 readings from two local reports with the same quantities computed directly from GT."""
import json, sys, numpy as np
from pathlib import Path
from viobench.tools.datasets.storage import read_episode
from decode13 import decode
B, I = Path.home() / "r13val/B/report-stageB", Path.home() / "r13val/I/report-r13inj"
zips = sys.argv[1:5]; scales = [1.03, 0.95, 1.07, 0.98]
rb = {e["hash"]: e for e in json.load(open(B / "report.json"))["episodes"]}
ri = {e["hash"]: e for e in json.load(open(I / "report.json"))["episodes"]}
for z, s in zip(zips, scales):
    ep = read_episode(z); h = ep.hash
    g = ep.ground_truth_state()[:, :3]
    p = np.loadtxt(B / "logs" / h / "estimate.tum")[:, 1:4]
    d = (s - 1) * p; e = p - g
    true = dict(S=float((d**2).sum()), dl=float((d[-1]**2).sum()), F=float((d*e).sum()), Flast=float(d[-1] @ e[-1]))
    r = decode(rb[h]["metrics"], ri[h]["metrics"], s)
    print(f"{h[:8]} N={len(p)} ok={r['ok']}")
    for k in ["S", "dl", "F", "Flast"]:
        print(f"   {k:5s} decoded {r[k]: .6f}  direct {true[k]: .6f}  diff {r[k]-true[k]: .2e}")
