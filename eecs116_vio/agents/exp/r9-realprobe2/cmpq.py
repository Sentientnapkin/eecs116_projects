"""dev helper: injected vs recovered timing/geometry for every fit variant, from ~/r9quick/*/ (quick.sh / dev.sh).
    python3 cmpq.py [DIR]"""
import glob, json, os, re, sys
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/r9quick")
TR = json.load(open(os.path.expanduser("~/data/r9test/truth.json")))


def butter_delay(fc, fs):
    K = np.tan(np.pi * fc / fs); q = np.sqrt(2.0); den = 1 + q * K + K * K
    n = K * K / den
    b = np.array([n, 2 * n, n]); a = np.array([1, 2 * (K * K - 1) / den, (1 - q * K + K * K) / den])
    i = np.arange(3)
    return ((i * b).sum() / b.sum() - (i * a).sum() / a.sum()) / fs


def truth(name):
    t = TR.get(name)
    if t is None:
        return None
    lag = t.get("dt", 0.0)
    if t.get("lp") and t["lp"][1] == "causal":
        lag += butter_delay(t["lp"][0], t.get("imu_src_hz") or 200.0)
    phi = [-v for v in t.get("phi_cfg", [0, 0, 0])]
    return dict(lag=1000 * lag, rho=1000 * t.get("rho", 0.0), k1=t.get("k1", 0.0), m=1 / t.get("gscale", 1.0) - 1, phi=phi)


errs = {}
for d in sorted(glob.glob(f"{D}/*/")):
    name = os.path.basename(d.rstrip("/"))
    f = glob.glob(f"{d}report-*/logs/*/stderr.txt") or glob.glob(f"{d}debug/report-*/logs/*/stderr.txt")
    if not f:
        continue
    s = open(f[0]).read()
    t = truth(name)
    print(f"== {name}  inj: " + (f"lag {t['lag']:.1f} rho {t['rho']:.0f} k1 {t['k1']:+.2f} M-1 {t['m']:+.4f} phi {np.round(np.array(t['phi']) * 1000, 1)}" if t else "default"))
    for line in re.findall(r"RAWF (.*)", s):
        kv = dict(re.findall(r"(\w+)=(\S+)", line))
        M = [float(v) for v in kv["M"].replace(";", ",").split(",")]
        ph = [0.5 * (M[7] - M[5]), 0.5 * (M[2] - M[6]), 0.5 * (M[3] - M[1])]
        g = lambda k: float(kv[k])
        print(f"   v{kv['v']} tau x/y/z {1000 * g('tx'):6.2f} {1000 * g('ty'):6.2f} {1000 * g('tz'):6.2f} (se {1000 * g('se_tx'):.2f} {1000 * g('se_ty'):.2f} {1000 * g('se_tz'):.2f}) "
              f"rho {1000 * g('rho'):6.2f} ({1000 * g('se_rho'):.2f}) k1 {g('k1'):+.4f} ({g('se_k1'):.4f}) Mdiag {M[0]:+.4f} {M[4]:+.4f} {M[8]:+.4f} phi mrad {np.round(np.array(ph) * 1000, 1)}")
        if t:
            v = kv["v"]
            e = errs.setdefault(v, {k: [] for k in ("tau_c", "tau_y", "tau_z", "rho", "k1", "my", "phi")})
            e["tau_c" if kv["common"] == "1" else "tau_y"].append(1000 * g("ty") - t["lag"])
            if kv["common"] == "0":
                e["tau_z"].append(1000 * g("tz") - t["lag"])
            e["rho"].append(1000 * g("rho") - t["rho"]); e["k1"].append(g("k1") - t["k1"]); e["my"].append(M[4] - t["m"])
            e["phi"] += [1000 * (ph[i] - t["phi"][i]) for i in range(3)]
print("\nerror (recovered - injected): mean / rms   [tau, rho ms; k1; M_yy; phi mrad]")
for v, e in sorted(errs.items()):
    print(f"  v{v}: " + "  ".join(f"{k} {np.mean(x):+.3g}/{np.sqrt(np.mean(np.square(x))):.3g}" for k, x in e.items() if x))
