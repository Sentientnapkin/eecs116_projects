"""calib.py NPZDIR [k] : map worst_episodes.txt rows to server episodes in match_table.json (by fov / v0 / gyro),
print server ATE vs mean twin ATE (wasm index k in the vpar5 npz, default 2 = r5kc)."""
import json, sys, os, glob, numpy as np
A = os.path.dirname(os.path.abspath(__file__)) + "/../../.."
m = json.load(open(A + "/../stage3/twin/match_table.json"))
P = json.load(open(A + "/../stage3/probe_decoded.json"))
rows = [l.split() for l in open(A + "/worst_episodes.txt") if not l.startswith("#") and l.strip() and not l.startswith("ATE")]
D = sys.argv[1]; k = int(sys.argv[2]) if len(sys.argv) > 2 else 2
out = []
for r in rows:
    ate, h, sc, fov, v0, gy = float(r[0]), r[1], r[2], float(r[5]), float(r[6]), float(r[7])
    best = [i for i, p in enumerate(P) if p["hash"].startswith(h)][0]
    tw = m["twin120"][best]; a = []
    for t in tw:
        f = f"{D}/{t}.npz"
        if os.path.exists(f): a.append(float(np.load(f)[f"a{k}"]))
    out.append((ate, h, sc, best + 1, a, tw))
    print(f"{ate:.2f} {h} {sc:6s} ep{best+1:2d} twin mean {np.mean(a):.3f} [{' '.join(f'{x:.2f}' for x in a)}]")
s = np.array([o[0] for o in out]); t = np.array([np.mean(o[4]) for o in out])
rk = lambda x: np.argsort(np.argsort(x)); print("spearman server vs twin mean: %.3f" % np.corrcoef(rk(s), rk(t))[0, 1], " pearson %.3f" % np.corrcoef(s, t)[0, 1])
json.dump([{"ate": o[0], "hash": o[1], "scene": o[2], "ep": o[3], "twins": o[5], "twin_ate": o[4]} for o in out], open(os.path.dirname(os.path.abspath(__file__)) + "/../calib.json", "w"), indent=1)
