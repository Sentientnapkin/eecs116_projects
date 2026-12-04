"""Validate + calibrate r9 on the local runs (run_val.sh): constant base fuel, bit-exact payloads (release decode vs
debug printout), every metric finite, and recovered vs INJECTED values (mkeps2.py truth.json).

    python3 calib_r9.py [VALDIR] [--json OUT]        (WSL venv)
"""
import glob, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decode_r9 as D
from viobench.tools.datasets.storage import read_episode

OUT = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.expanduser("~/r9val")
TRUTH = json.load(open(os.path.expanduser("~/data/r9test/truth.json")))
BI = 1 << 20


def butter_delay(fc, fs):
    """DC group delay (s) of mkeps2's causal 2nd-order Butterworth"""
    K = np.tan(np.pi * fc / fs); q = np.sqrt(2.0); den = 1 + q * K + K * K
    n = K * K / den
    b = np.array([n, 2 * n, n]); a = np.array([1, 2 * (K * K - 1) / den, (1 - q * K + K * K) / den])
    i = np.arange(3)
    return ((i * b).sum() / b.sum() - (i * a).sum() / a.sum()) / fs


def runs_of(dup_at):
    s = sorted(set(dup_at))
    runs = []
    for d in s:
        if runs and d == runs[-1][1] + 1:
            runs[-1][1] = d
        else:
            runs.append([d, d])
    return runs


def parse_kv(line):
    return {k: v for k, v in re.findall(r"(\w+)=(\S+)", line)}


rows, fails, summary = [], 0, []
for d in sorted(glob.glob(f"{OUT}/*/")):
    name = os.path.basename(d.rstrip("/"))
    try:
        rel = json.load(open(glob.glob(f"{d}release/report-*/report.json")[0]))["episodes"][0]
        fuel = np.load(glob.glob(f"{d}release/report-*/logs/*/fuel.npy")[0]).astype(np.int64)
        err = open(glob.glob(f"{d}debug/report-*/logs/*/stderr.txt")[0]).read()
        reld = json.load(open(glob.glob(f"{d}debug/report-*/report.json")[0]))["episodes"][0]
    except IndexError:
        print(name, "MISSING RUN"); fails += 1; continue
    N = len(fuel)
    nb = np.zeros(N, np.int64)
    for m in re.finditer(r"PROBEF k=(\d+) Q=(\d+) nb=(\d+)", err):
        nb[int(m.group(1))] = int(m.group(3))
    lastQ = int(re.findall(r"PROBEF k=\d+ Q=(\d+)", err)[-1])
    XI = int(re.search(r"PROBEI XI=(\d+)", err).group(1))
    base = fuel - 11 * nb
    b1 = np.unique(base[1:])
    init_base = rel["fuel_init"] - 11 * (BI + 2 * XI)
    if D.W_BASE is None:
        D.W_BASE, D.INIT_BASE = int(b1[0]), int(init_base)
    ok_base = b1.size == 1 and b1[0] == D.W_BASE and init_base == D.INIT_BASE
    dec = D.decode_episode(rel)
    L = parse_kv(re.search(r"PROBEL (.*)", err).group(1))
    E = parse_kv(re.search(r"PROBEE (.*)", err).group(1))
    want = {"XI": XI, "vel": int(L["QVEL"]), "ang": int(L["QANG"]), "ate_A": int(L["QA"]), "rpe_C": int(L["QC"]), "fd": lastQ,
            "p95": int(E["X2"]), "p99": int(E["X3"]), "max": int(E["X4"])}
    med = dict(re.findall(r"PROBEM k=(\d+) P=(\d+)", err))
    if "median_window_frames" in dec:
        want["median"] = int(med.get(str(dec["median_window_frames"][1]), -1))
    mism = {k: (dec["payloads"].get(k), v) for k, v in want.items() if dec["payloads"].get(k) != v}
    bad = [k for k, v in dec["checks"].items() if not v]
    # the debug build must produce the same metrics/outputs (only stderr differs)
    same = all(rel["metrics"][k] == reld["metrics"][k] for k in rel["metrics"])
    rawm = {}
    for line in re.findall(r"RAWM (.*)", err):
        rawm.update(parse_kv(line))
    rawe = parse_kv(re.search(r"RAWE (.*)", err).group(1))
    wall = open(d + "release/wall.txt").read().strip()
    print(f"{name}: N={N} base(k>=1) {b1.tolist()[:3]} f0extra={int(base[0]) - D.W_BASE} init_base={init_base} wall={wall}s "
          f"max={fuel.max():,} total={fuel.sum():,} init={rel['fuel_init']:,}")
    print(f"   checks {'ALL OK' if not bad else bad} {dec['errors'] or ''}; payload mismatches vs debug: {mism or 'none'}; "
          f"debug==release metrics {same}; ar {dec.get('ar_info')}")
    if not ok_base or bad or mism or not same:
        fails += 1
    summary.append((name, N, ok_base, not bad, not mism, same))
    r = {"name": name, "N": N, "dec": dec, "rawm": rawm, "rawe": rawe, "wall": float(wall), "max": int(fuel.max()),
         "total": int(fuel.sum()), "init": int(rel["fuel_init"]), "metrics": rel["metrics"]}
    t = TRUTH.get(name)
    if t is not None:
        ep = read_episode(os.path.expanduser(f"~/data/r9test/{name}.zip"), frames="none")
        lag = t.get("dt", 0.0)
        if t.get("lp") and t["lp"][1] == "causal":
            lag += butter_delay(t["lp"][0], t.get("imu_src_hz") or 200.0)
        imu = ep.imu[ep.imu[:, 0] <= ep.frame_times[19] + 1e-6]
        imu = imu[-200:]
        am, gm = imu[:, 1:4].mean(0), imu[:, 4:7].mean(0)
        runs = runs_of(t.get("dup_at", []))
        gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
        r["truth"] = {"lag": lag, "rho": t.get("rho", 0.0), "k1": t.get("k1", 0.0), "gscale": t.get("gscale", 1.0),
                      "g_dir": (am / np.linalg.norm(am)).tolist(), "gyro1s": gm.tolist(), "ndup": len(set(t.get("dup_at", []))),
                      "burst": max([b - a + 1 for a, b in runs], default=0), "mingap": min(gaps) if gaps else None,
                      "imu": "lp%s" % (t["lp"],) if t.get("lp") else (f"interp{t['imu_src_hz']}" if t.get("imu_src_hz") else "white"),
                      "img": ("up2+" if t.get("up2") else "") + (f"jpeg{t['jpeg']}" if t.get("jpeg") else "") or "plain"}
    rows.append(r)

print("\nSUMMARY name N base_ok checks_ok payloads_exact debug_eq_release")
for s in summary:
    print(*s)
print("FAILS", fails, " W_BASE", D.W_BASE, " INIT_BASE", D.INIT_BASE)

# ---------------------------------------------------------------- calibration tables
cal = [r for r in rows if "truth" in r]
print(f"\nCALIBRATION ({len(cal)} injected episodes): timing/geometry tables are in cmpq.py output; here gravity, start gyro")
err = {k: [] for k in ("gy", "gz", "gm")}
for r in cal:
    t = r["truth"]
    g2 = r["dec"].get("gravity_softness_x2", {})
    if g2:
        err["gy"].append(g2["g_dir_y"] - t["g_dir"][1]); err["gz"].append(g2["g_dir_z"] - t["g_dir"][2])
    g3 = r["dec"].get("startgyro_softness_x3", {})
    if g3:
        err["gm"] += [g3["gyro_mean_1s"][i] - t["gyro1s"][i] for i in range(3)]
print("decoded - truth: bias / std / max|err| (gravity direction components; gyro mean over frames 0..19, rad/s)")
for k, v in err.items():
    if v:
        v = np.array(v, float)
        print(f"  {k:8s} n={len(v):2d} bias {v.mean():+.4f} std {v.std():.4f} max|err| {np.abs(v).max():.4f}")

print("\nIMU / image / dup fields vs injected")
for r in cal:
    t, dd = r["truth"], r["dec"]
    md, ia = dd.get("imu_periodicity_firsthalf", {}), dd.get("imu_spectrum", {})
    wh, x2, x3, x4 = dd.get("whole_episode", {}), dd.get("gravity_softness_x2", {}), dd.get("startgyro_softness_x3", {}), dd.get("softness_x4", {})
    m, e = r["rawm"], r["rawe"]
    print(f"{r['name']:15s} imu={t['imu']:14s} ha={m['ha']} hg={m['hg']} sm={float(m['sm']):.3f} hbg={m['hbg']} hba={m['hba']} dec_med={md}")
    print(f"{'':15s} img={t['img']:10s} blk={float(e['blkx']):.3f}/{float(e['blky']):.3f} par={float(e['parx']):.3f}/{float(e['pary']):.3f} "
          f"msr={float(e['r12']):.3f},{float(e['r24']):.3f},{float(e['r48']):.3f} chroma={float(e['rc12']):.3f}  "
          f"dup inj {t['ndup']}/{t['burst']}/{t['mingap']} dec {wh.get('dup_frames')}/{wh.get('longest_dup_burst')}/{wh.get('min_gap_between_dup_runs')}  "
          f"band={m['band']} corn={m['corn']} occ={m['occ']} eh={m['eh']} tex={m['tex']}")

syn = [r for r in rows if "truth" not in r]
print(f"\nDEFAULT-CONFIG synthetic flights ({len(syn)}): checks")
for r in syn:
    print(f"  {r['name']}: checks {'OK' if all(r['dec']['checks'].values()) else 'FAIL'} timing {r['dec'].get('timing')}")

print("\nCOST: max fuel/frame, init, total, wall (local)")
for r in sorted(rows, key=lambda r: r["N"]):
    print(f"  {r['name']:28s} N={r['N']:5d} max {r['max']:.3e} init {r['init']:.3e} total {r['total']:.3e} wall {r['wall']:.0f}s")
if "--json" in sys.argv:
    json.dump(rows, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1, default=float)
