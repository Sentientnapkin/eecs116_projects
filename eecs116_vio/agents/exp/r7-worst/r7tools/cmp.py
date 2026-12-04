"""cmp.py SETNAME BASE CAND... : mean ATE of each candidate vs BASE on results/<tag>__SETNAME.json, split by initial tilt (tilt0.json if known),
plus peak fuel ratio and the 5 biggest per-flight changes."""
import json, sys, pathlib, numpy as np
H = pathlib.Path(__file__).resolve().parent.parent
T = json.loads((H / "tilt0.json").read_text()) if (H / "tilt0.json").exists() else {}
S, B = sys.argv[1], sys.argv[2]
ld = lambda t: json.loads((H / "results" / f"{t}__{S}.json").read_text())["flights"]
b = ld(B)
for c in sys.argv[3:]:
    try: f = ld(c)
    except FileNotFoundError: print(c, "missing"); continue
    n = sorted(k for k in b if b[k]["ate"] is not None and (f.get(k) or {}).get("ate") is not None)
    x = np.array([b[k]["ate"] for k in n]); y = np.array([f[k]["ate"] for k in n])
    t = np.array([T.get(k, {}).get("tilt0", np.nan) for k in n])
    s = f"{c:10s} n={len(n)} {x.mean():.4f} -> {y.mean():.4f} ({100*(y.mean()/x.mean()-1):+.1f}%)"
    for lo, hi in ((20, 99), (10, 20), (0, 10)):
        m = (t >= lo) & (t < hi)
        if m.sum(): s += f" | tilt[{lo},{hi}) n{m.sum()} {x[m].mean():.3f}->{y[m].mean():.3f}"
    pb = max(b[k]["fuel_max"] for k in n); pc = max(f[k]["fuel_max"] for k in n)
    s += f" | peak x{pc/pb:.3f} | better {np.mean(y < x):.0%}"
    print(s)
    d = y - x; o = np.argsort(d)
    print("   best:", " ".join(f"{n[i]}:{x[i]:.2f}->{y[i]:.2f}" for i in o[:4]), " worst:", " ".join(f"{n[i]}:{x[i]:.2f}->{y[i]:.2f}" for i in o[-3:]))
