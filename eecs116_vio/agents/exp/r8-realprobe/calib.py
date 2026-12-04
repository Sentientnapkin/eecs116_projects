"""Check r8 on the local validation runs (run_val.sh): constant base fuel, exact payloads vs the debug build, decoded
values vs the episodes' true config.   python3 calib.py   (WSL venv)"""
import glob, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decode_real as D
from viobench.tools.datasets.storage import read_episode

OUT = os.path.expanduser("~/r8val")
B = dict(S=1 << 17, B2=1 << 22, B3=1 << 25, B4=1 << 27, BI=1 << 20)
fails = 0
summary = []
for d in sorted(glob.glob(f"{OUT}/*/")):
    name = os.path.basename(d.rstrip("/"))
    try:
        rel = json.load(open(glob.glob(f"{d}release/report-*/report.json")[0]))["episodes"][0]
        fuel = np.load(glob.glob(f"{d}release/report-*/logs/*/fuel.npy")[0]).astype(np.int64)
        err = open(glob.glob(f"{d}debug/report-*/logs/*/stderr.txt")[0]).read()
    except IndexError:
        print(name, "MISSING RUN"); fails += 1; continue
    N = len(fuel)
    nb = np.zeros(N, np.int64)
    for m in re.finditer(r"PROBEF k=(\d+) Q=(\d+) nb=(\d+)", err):
        nb[int(m.group(1))] = int(m.group(3))
    lastQ = int(re.findall(r"PROBEF k=\d+ Q=(\d+)", err)[-1])
    XI, QVEL, QANG = (int(v) for v in re.search(r"PROBEI XI=(\d+) QVEL=(\d+) QANG=(\d+)", err).groups())
    base = fuel - 11 * nb
    b1 = np.unique(base[1:])
    init_base = rel["fuel_init"] - 11 * (B["BI"] + 2 * XI)
    ok_base = b1.size == 1 and b1[0] == D.W_BASE
    print(f"{name}: N={N} base(k>=1) unique={b1.tolist()[:4]} frame0 extra={base[0] - D.W_BASE} init_base={init_base} "
          f"wall={open(d + 'release/wall.txt').read().strip()}s  max_fuel={fuel.max():,} total={fuel.sum():,} init={rel['fuel_init']:,}")
    D.INIT_BASE = init_base if D.INIT_BASE is None else D.INIT_BASE
    dec = D.decode_episode(rel)
    # exact payload comparison with the debug build
    med = re.findall(r"PROBEM k=(\d+) P=(\d+)", err)
    E = re.search(r"PROBEE X2=(\d+) X3=(\d+) X4=(\d+)", err)
    want = {"XI": XI, "vel": QVEL, "ang": QANG, "fd": lastQ}
    if E:
        want.update(p95=int(E.group(1)), p99=int(E.group(2)), max=int(E.group(3)))
    if "median_window_frames" in dec:
        last = dec["median_window_frames"][1]
        want["median"] = int(dict(med)[str(last)]) if str(last) in dict(med) else None
    mism = {k: (dec["payloads"].get(k), v) for k, v in want.items() if dec["payloads"].get(k) != v}
    bad = [k for k, v in dec["checks"].items() if not v]
    cfg = re.search(r"PROBECFG (.*)", err).group(1)
    print(f"   checks {'ALL OK' if not bad else bad} {dec['errors'] or ''}; payload mismatches vs debug: {mism or 'none'}")
    print(f"   debug cfg: {cfg}")
    print(f"   decoded : init {dec.get('init')} vel {dec.get('camera_vel')} ang {dec.get('camera_ang', {}).get('rotvec')} tz {dec.get('camera_ang', {}).get('tz')}")
    print(f"   residuals: v0x {dec.get('vel_residual')} w0x {dec.get('ang_residual')} p_last_x {dec.get('fd_residual')}")
    if not ok_base or bad or mism:
        fails += 1
    summary.append((name, N, ok_base, not bad, not mism))
print("\nSUMMARY name N base_ok checks_ok payloads_exact")
for s in summary:
    print(*s)
print("FAILS", fails)
