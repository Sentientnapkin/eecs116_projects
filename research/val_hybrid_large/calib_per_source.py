"""Gate 1: Calibrate 9+1 server WASMs per-source on 75 held-out real episodes of viobench-hybrid-large."""
from __future__ import annotations

import json
import statistics as st
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("/data/backups/rganapa/Sebastian/eecs116_projects/eecs116_vio")
ZIPS_DIR = Path("/data/backups/rganapa/Sebastian/tmp/hl_cal_val")
OUT_DIR = Path("/data/backups/rganapa/Sebastian/tmp/hl_cal_reports")
VIOBENCH = "/data/backups/rganapa/Sebastian/venv-teacher/bin/viobench"

WASMS = {
    "base": Path("/data/backups/rganapa/Sebastian/tmp/r14_fuel/tav_base.wasm"),
    "s1b149": ROOT / "agents/exp/r12-dispatch/v_s1b149.wasm",
    "r10": ROOT / "submissions/r10_realgate.wasm",
    "g5": ROOT / "agents/exp/r12-dispatch/v_g5.wasm",
    "tg7": ROOT / "agents/exp/r12-dispatch/v_tg7.wasm",
    "fsp10": ROOT / "agents/exp/r12-dispatch/v_fsp10.wasm",
    "govb56": ROOT / "agents/exp/r12-dispatch/v_govb56.wasm",
    "vsc": ROOT / "submissions/r4_vscexact.wasm",
    "r1": ROOT / "agents/exp/r1-fuelexact/r1-fuelexact.wasm",
    "fb1": ROOT / "agents/exp/r12-dispatch/v_fb1.wasm",
}

SERVER_REAL13 = {
    "base": 0.615, "r10": 0.657, "s1b149": 0.670, "vsc": 0.687,
    "g5": 0.818, "r1": 0.888, "fsp10": 1.011, "govb56": 1.345, "tg7": 1.631,
}


def run_one(tag: str, wasm: Path, zips: list[Path]) -> tuple[str, Path]:
    cwd = OUT_DIR / tag
    cwd.mkdir(parents=True, exist_ok=True)
    done = cwd / "done.json"
    if done.exists():
        return tag, done
    subprocess.run([VIOBENCH, "evaluate", str(wasm), *[str(z) for z in zips]], cwd=str(cwd), check=True, stdout=subprocess.DEVNULL)
    rj = sorted(cwd.glob("report-*/report.json"))[-1]
    done.write_text(rj.read_text())
    return tag, done


def spearman(a: list[float], b: list[float]) -> float:
    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(o):
            r[i] = float(k)
        return r
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    return 1.0 - 6.0 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))


def kendall(a: list[float], b: list[float]) -> float:
    n = len(a)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            sa = (a[i] > a[j]) - (a[i] < a[j])
            sb = (b[i] > b[j]) - (b[i] < b[j])
            if sa * sb > 0:
                conc += 1
            elif sa * sb < 0:
                disc += 1
    return (conc - disc) / (0.5 * n * (n - 1))


def analyze() -> None:
    rows = {}
    for tag in WASMS:
        p = OUT_DIR / tag / "done.json"
        if not p.exists():
            continue
        eps = json.loads(p.read_text())["episodes"]
        rows[tag] = {(e.get("name") or e.get("hash")): e["metrics"]["ate_rmse"] for e in eps}

    tags9 = [t for t in SERVER_REAL13 if t in rows]
    common = sorted(set.intersection(*(set(rows[t]) for t in rows)))
    print(f"Loaded {len(rows)} WASMs x {len(common)} common episodes")

    subsets = {
        "ALL (75)": lambda n: True,
        "EuRoC (18)": lambda n: n.startswith("eu_"),
        "TUM-VI (24)": lambda n: n.startswith("tum_"),
        "Hilti21 (15)": lambda n: n.startswith("hil_"),
        "UZH-FPV (18)": lambda n: n.startswith("uzh_"),
        "EuRoC+TUM+Hilti (57)": lambda n: not n.startswith("uzh_"),
        "Clean all (28)": lambda n: n.endswith("_cln"),
        "Degraded all (47)": lambda n: not n.endswith("_cln"),
        "TUM-VI deg (16)": lambda n: n.startswith("tum_") and not n.endswith("_cln"),
        "Hilti21 cln (5)": lambda n: n.startswith("hil_") and n.endswith("_cln"),
        "Hilti21 deg (10)": lambda n: n.startswith("hil_") and not n.endswith("_cln"),
    }

    for label, pred in subsets.items():
        sub_names = [n for n in common if pred(n)]
        if not sub_names:
            continue
        means = [st.mean(rows[t][n] for n in sub_names) for t in tags9]
        meds = [st.median(rows[t][n] for n in sub_names) for t in tags9]
        srv = [SERVER_REAL13[t] for t in tags9]
        sp_m = spearman(srv, means)
        kd_m = kendall(srv, means)
        sp_d = spearman(srv, meds)
        kd_d = kendall(srv, meds)
        print(f"\n=== {label} (n={len(sub_names)}) | mean: rho={sp_m:+.3f}, tau={kd_m:+.3f} | med: rho={sp_d:+.3f}, tau={kd_d:+.3f} ===")
        for t, s_val, m_val, md_val in sorted(zip(tags9, srv, means, meds), key=lambda x: x[1]):
            print(f"  {t:8s}: srv={s_val:6.3f} | loc_mean={m_val:7.3f} | loc_med={md_val:7.3f}")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zips = sorted(ZIPS_DIR.glob("*.zip"))
    print(f"Evaluating {len(WASMS)} WASMs on {len(zips)} episodes...")
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(run_one, tag, w, zips) for tag, w in WASMS.items()]
        for f in as_completed(futs):
            tag, path = f.result()
            print(f"  finished {tag} -> {path}")
    analyze()
