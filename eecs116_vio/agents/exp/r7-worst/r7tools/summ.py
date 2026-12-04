"""summ.py SET CAND [CAND ...] : candidate vs base on SET, per nudge draw (n0 = '', _a, _b), pooled.
Base draws: r5kc, nudge_a, nudge_b. Prints d% per draw (mean ATE ratio - 1), the 3-draw mean ratio, a flight-bootstrap CI of
the pooled ratio, class split, and the peak fuel ratio (max over flights and draws)."""
import json, sys, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parent.parent / "results"
S = {"heldout": "sets_heldout_s3", "pool2": "pool2_s3v3te64"}.get(sys.argv[1], sys.argv[1])
BASE = {"": "r5kc", "_a": "nudge_a", "_b": "nudge_b", "_c": "nudge_c", "_d": "nudge_d"}
def load(t):
    p = R / f"{t}__{S}.json"
    return json.loads(p.read_text())["flights"] if p.exists() else None
def row(c):
    cs, bs, out = [], [], []
    pk_c = pk_b = 0
    for s, bt in BASE.items():
        cf, bf = load(c + s if not c.startswith("=") else c[1:] + s), load(bt)
        if cf is None or bf is None:
            if s in ("", "_a", "_b"): out.append("   n/a")
            continue
        n = sorted(k for k in bf if bf[k]["ate"] is not None and (cf.get(k) or {}).get("ate") is not None)
        ca = np.array([cf[k]["ate"] for k in n]); ba = np.array([bf[k]["ate"] for k in n])
        cs.append(ca); bs.append(ba); out.append(f"{100 * (ca.mean() / ba.mean() - 1):+6.1f}")
        pk_c = max(pk_c, max(cf[k]["fuel_max"] for k in n)); pk_b = max(pk_b, max(bf[k]["fuel_max"] for k in n))
    if not cs: return f"{c:12s} no results"
    C, B = np.mean(cs, 0) if len(set(map(len, cs))) == 1 else None, None
    C = np.concatenate(cs); B = np.concatenate(bs)
    rng = np.random.default_rng(0); nf = len(cs[0]); k = len(cs)
    Cm = np.array(cs).mean(0) if len(set(map(len, cs))) == 1 else C; Bm = np.array(bs).mean(0) if len(set(map(len, bs))) == 1 else B
    idx = rng.integers(0, len(Cm), (5000, len(Cm)))
    boot = Cm[idx].mean(1) / Bm[idx].mean(1) - 1
    lo, hi = np.percentile(boot, [2.5, 97.5]) * 100
    names = sorted(k_ for k_ in load(BASE[""]) if load(BASE[""])[k_]["ate"] is not None)
    cls = ""
    if len(Cm) == len(names):
        for cl in ("ro", "wa", "fo"):
            m = np.array([f"-{cl}-" in x for x in names]); cls += f" {cl} {100 * (Cm[m].mean() / Bm[m].mean() - 1):+5.1f}"
    return f"{c:12s} draws {' '.join(out)} | {len(cs)}-draw {100 * (Cm.mean() / Bm.mean() - 1):+5.1f}% [{lo:+.1f},{hi:+.1f}] |{cls} | peak {pk_c:,.0f} x{pk_c / max(pk_b, 1):.3f} | better {np.mean(Cm < Bm):.0%}"
for c in sys.argv[2:]: print(row(c))
