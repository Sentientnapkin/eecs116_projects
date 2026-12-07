"""eval_hybrid_sn.py: Splice a trained smallnet checkpoint into a scratch copy of r10.c,
verify q16 Torch-vs-WASM numeric parity & fuel, compile WASM, and evaluate on
TUM-VI (24), EuRoC (18), and val749 against baseline.

Never modifies eecs116_vio/agents/exp/. All scratch builds & reports live under
/data/backups/rganapa/Sebastian/tmp/smallnet_hybrid/evals/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/data/backups/rganapa/Sebastian/eecs116_projects/gen3/agents/smallnet/tools")
sys.path.insert(0, "/data/backups/rganapa/Sebastian/gen3/agents/netv2/tools")

import lv4
import lv5
import mksn

SEB = Path("/data/backups/rganapa/Sebastian")
R10_SRC = SEB / "eecs116_projects/eecs116_vio/agents/exp/r13-errfit/src_t3/r10.c"
CLANG = SEB / "tmp/viobench-toolchain/wasi-sdk/bin/clang"
SYSROOT = SEB / "tmp/viobench-toolchain/wasi-sdk/share/wasi-sysroot"
NAT = SEB / "baselines/viobench-e173f4a/viobench/solution/runtime/native"
VIOBENCH = str(SEB / "venv-teacher/bin/viobench")
VIOBENCH_PY = str(SEB / "venv-viobench-9b1b079/bin/python")

HYB_CACHE = SEB / "tmp/smallnet_hybrid/cache"
EVAL_ROOT = SEB / "tmp/smallnet_hybrid/evals"
REAL_VAL_DIR = SEB / "tmp/hl_cal_val"
VAL749_DIR = SEB / "gen3/pools/val749"

R10_BASE_FLAGS = [
    "-mllvm", "-disable-lsr", "-mllvm", "-unroll-threshold=3000",
    "-mllvm", "-unroll-max-count=16", "-mllvm", "-inline-threshold=1000",
    "-DP1A_CAL=1", "-DVVP_DEFER=0", "-DTA_MODE=0", "-DGOV_B=3.8e6",
    "-DDETECT_MIN_SCORE=100", "-DR5_PRE=0", "-DT3_QR_ZSKIP=1",
    "-DR10_VIMU=1", "-DR10_DUP=1", "-DR10_BG=1", "-DR10_NOISE=1",
    "-DR10_GNS=0.5", "-DR10_GOVB=3400000", "-DR10_NOTHR=1", "-DR10_NOFWD=1",
]


def calib_hybrid(net: lv5.SNet, c: dict, nfl: int = 24) -> list[float]:
    """Calibrate q16 per-layer input max over 12 real val + 12 synth val749 flights."""
    rf = sorted((HYB_CACHE / "val").glob("*.npz"))
    rf = [f for f in rf if not f.name.startswith("s3")]
    sf = sorted((HYB_CACHE / "val749").glob("*.npz"))
    pick = rf[::max(1, len(rf) // (nfl // 2))][: nfl // 2] + sf[::max(1, len(sf) // (nfl // 2))][: nfl // 2]
    Dd = lv4.D(pick, "cpu", (0,))
    st_idx = Dd.starts()
    mx = [0.0] * (len(net.cnn) // 3)
    hooks = [
        net.cnn[3 * l].register_forward_hook(lambda m, i, o, l=l: mx.__setitem__(l, max(mx[l], float(i[0].abs().max()))))
        for l in range(len(mx))
    ]
    with torch.no_grad():
        for i in range(0, len(st_idx), 1024):
            img, vec, _ = lv5.build_any(Dd, st_idx[i : i + 1024], False, None, c)
            net(img, vec)
    for h in hooks:
        h.remove()
    return mx


def generate_sn_block(run_dir: Path, ckpt_name: str, q16: int = 1, stepf: float = 120e3):
    """Generate SN C block + measure snbench fuel + run q16 Torch-vs-WASM parity check."""
    j = json.loads((run_dir / "result.json").read_text())
    c = j["cfg"]
    net = lv5.SNet(c)
    net.load_state_dict(torch.load(run_dir / ckpt_name, map_location="cpu"))
    net.eval()

    # Temporarily patch mksn.calib to use hybrid real+synth calibration & requested ckpt
    orig_calib = mksn.calib
    orig_load = torch.load

    def _calib_wrap(_net, _c, nfl=24):
        return calib_hybrid(_net, _c, nfl=nfl)

    def _load_wrap(p, *a, **kw):
        if Path(p).name == "best.pt" and Path(p).parent == run_dir:
            p = run_dir / ckpt_name
        return orig_load(p, *a, **kw)

    mksn.calib = _calib_wrap
    torch.load = _load_wrap
    try:
        blk, info = mksn.gen(str(run_dir), stepf=stepf, q16=q16)
    finally:
        mksn.calib = orig_calib
        torch.load = orig_load

    # Measure fuel via snbench-style isolated reactor wasm
    tmp = EVAL_ROOT / "_snbench_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    src = [
        "#include <stdint.h>", "#include <math.h>", "#include <string.h>", "#include <wasm_simd128.h>", blk,
        "static uint8_t img[230400];",
        '__attribute__((export_name("init"))) void init(void) { uint32_t s = 1; for (int i = 0; i < 230400; i++) { s = s * 1103515245u + 12345u; img[i] = s >> 24; }',
        "  double c = cos(0.03), s_ = sin(0.03); double R[9] = {c, 0, s_, 0, 1, 0, -s_, 0, c}; for (int i = 0; i < 9; i++) sn_Rc[i] = R[i];",
        "  sn_fx320 = 215.175; sn_cx320 = 159.5; sn_cy320 = 115.8; for (int i = 0; i < 19; i++) sn_vec[i] = 0.1f * i; }",
        '__attribute__((export_name("gray"))) void gray(void) { sn_gray(img, sn_g0); }',
        '__attribute__((export_name("step"))) int step(int k) { return sn_step(k); }',
        "int main(void) { return 0; }",
    ]
    (tmp / "b.c").write_text("\n".join(src))
    tmpdir = EVAL_ROOT / "tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    c_env = os.environ.copy()
    c_env["TMPDIR"] = str(tmpdir)
    subprocess.run(
        [str(CLANG), "-O3", "-msimd128", "-mexec-model=reactor", "-o", str(tmp / "b.wasm"), str(tmp / "b.c"), "-lm"],
        env=c_env, check=True,
    )
    bench_py = r"""
import wasmtime, sys, json
cfg = wasmtime.Config(); cfg.consume_fuel = True
e = wasmtime.Engine(cfg); s = wasmtime.Store(e); s.set_fuel(10**12)
w = wasmtime.WasiConfig(); s.set_wasi(w); l = wasmtime.Linker(e); l.define_wasi()
m = wasmtime.Module.from_file(e, sys.argv[1]); i = l.instantiate(s, m); ex = i.exports(s); ex['init'](s)
def f(fn, *a):
    f0 = s.get_fuel(); fn(s, *a); return f0 - s.get_fuel()
gray_f = f(ex['gray'])
k = 0; st = []
while True:
    f0 = s.get_fuel(); d = ex['step'](s, k); st.append(f0 - s.get_fuel()); k += 1
    if d: break
print(json.dumps({'gray': gray_f, 'steps': st}))
"""
    r = subprocess.run([VIOBENCH_PY, "-c", bench_py, str(tmp / "b.wasm")], capture_output=True, text=True, check=True)
    b = json.loads(r.stdout)
    costs = [int(round(x / 1000.0)) * 1000 for x in b["steps"]]
    gray_cost = int(round(b["gray"] / 1000.0)) * 1000
    assert len(costs) == info["steps"]
    blk_with_tab = blk + f"static const double sn_costtab[{len(costs)}] = {{{', '.join(map(str, costs))}}};\n"
    print(
        f"snbench {run_dir.name}/{ckpt_name}: gray={gray_cost/1e3:.0f}k steps={len(costs)} "
        f"steps_total={sum(costs)/1e6:.3f}M total_run={(sum(costs)+2*gray_cost)/1e6:.3f}M",
        flush=True,
    )
    return blk_with_tab, gray_cost


def splice_and_build(name: str, blk_with_tab: str | None, gray_cost: int | None, extra_defs: list[str] = ()) -> Path:
    work = EVAL_ROOT / name
    work.mkdir(parents=True, exist_ok=True)
    src_path = work / f"{name}.c"
    wasm_path = work / f"{name}.wasm"

    text = R10_SRC.read_text()
    if blk_with_tab is not None:
        assert gray_cost is not None
        text = re.sub(
            r"#define SN_GCG \d+.*?\n",
            f"#define SN_GCG {int(round(gray_cost * 1.1))}   /* governor charge for one low-res gray: snbench x 1.1 */\n",
            text,
            count=1,
        )
        m_start = text.index("/* GENERATED by smallnet/tools/mksn.py")
        m_end = text.index("static void lc_apply(void);", m_start)
        text = text[:m_start] + blk_with_tab + "\n" + text[m_end:]

    src_path.write_text(text)
    cmd = [
        str(CLANG), "--target=wasm32-wasip1", f"--sysroot={SYSROOT}",
        f"-I{NAT}", "-O3", "-DNDEBUG", "-O2", "-msimd128", "-O3",
        *R10_BASE_FLAGS, *extra_defs,
        "-mexec-model=reactor", "-Wl,--initial-memory=67108864", "-Wl,--strip-debug",
        str(src_path), "-o", str(wasm_path), "-lm",
    ]
    tmpdir = EVAL_ROOT / "tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    c_env = os.environ.copy()
    c_env["TMPDIR"] = str(tmpdir)
    subprocess.run(cmd, env=c_env, check=True)
    # Run viobench check
    subprocess.run([VIOBENCH, "check", str(wasm_path)], env=c_env, check=True, stdout=subprocess.DEVNULL)
    print(f"Built & checked {wasm_path} ({wasm_path.stat().st_size} bytes)", flush=True)
    return wasm_path


def eval_pool(wasm: Path, out_dir: Path, zips: list[Path], workers: int = 32) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    done_json = out_dir / "summary.json"
    if done_json.exists():
        return json.loads(done_json.read_text())

    shared = EVAL_ROOT / "vb_cache"
    shared.mkdir(parents=True, exist_ok=True)
    tmpdir = EVAL_ROOT / "tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        XDG_CACHE_HOME=str(shared),
        VIOBENCH_COMPILE_LOCK=str(shared / "compile.lock"),
        TMPDIR=str(tmpdir),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    # Warm module compile cache once by checking or let first evaluate populate XDG_CACHE_HOME

    def run_one(z: Path) -> dict:
        w = out_dir / "eps" / z.stem
        w.mkdir(parents=True, exist_ok=True)
        rep = sorted(w.glob("report-*/report.json"))
        if not rep:
            subprocess.run(
                [VIOBENCH, "evaluate", str(wasm), str(z)],
                cwd=str(w), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )
            rep = sorted(w.glob("report-*/report.json"))
        if not rep:
            return {"name": z.stem, "ate": None, "fuel_max": None, "err": "no_report"}
        data = json.loads(rep[-1].read_text())
        ep = data["episodes"][0]
        return {
            "name": z.stem,
            "ate": ep["metrics"]["ate_rmse"],
            "fuel_max": ep.get("fuel_per_frame_max"),
            "err": ep.get("error"),
        }

    t0 = time.time()
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, z) for z in zips]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 50 == 0 or i == len(zips):
                print(f"  [{out_dir.name}] {i}/{len(zips)} ({time.time()-t0:.1f}s)", flush=True)
    rows.sort(key=lambda r: r["name"])
    ok = [r for r in rows if r["ate"] is not None]
    ates = [r["ate"] for r in ok]
    fuels = [r["fuel_max"] for r in ok if r["fuel_max"] is not None]
    summary = {
        "n_ok": len(ok),
        "n_tot": len(rows),
        "mean_ate": st.mean(ates) if ates else None,
        "median_ate": st.median(ates) if ates else None,
        "gt3m": sum(a > 3.0 for a in ates),
        "max_fuel": max(fuels) if fuels else None,
        "rows": rows,
    }
    done_json.write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", type=Path, default=None, help="smallnet run dir (omit with --baseline)")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--val749", type=int, default=1)
    args = ap.parse_args()

    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    if args.baseline:
        wasm = splice_and_build(args.name, None, None)
    else:
        assert args.run is not None
        blk, gc = generate_sn_block(args.run, args.ckpt)
        wasm = splice_and_build(args.name, blk, gc)

    tum_zips = sorted(REAL_VAL_DIR.glob("tum_*.zip"))
    eu_zips = sorted(REAL_VAL_DIR.glob("eu_*.zip"))
    assert len(tum_zips) == 24 and len(eu_zips) == 18, (len(tum_zips), len(eu_zips))

    s_tum = eval_pool(wasm, EVAL_ROOT / args.name / "tumvi24", tum_zips, workers=min(args.workers, 24))
    s_eu = eval_pool(wasm, EVAL_ROOT / args.name / "euroc18", eu_zips, workers=min(args.workers, 18))
    print(
        f"[{args.name}] TUM-VI(24): ok={s_tum['n_ok']}/24 mean={s_tum['mean_ate']:.3f} med={s_tum['median_ate']:.3f} >3m={s_tum['gt3m']} max_fuel={s_tum['max_fuel']:,}"
    )
    print(
        f"[{args.name}] EuRoC(18):  ok={s_eu['n_ok']}/18 mean={s_eu['mean_ate']:.3f} med={s_eu['median_ate']:.3f} >3m={s_eu['gt3m']} max_fuel={s_eu['max_fuel']:,}"
    )
    if args.val749:
        v749_zips = sorted(VAL749_DIR.glob("*.zip"))
        s_v7 = eval_pool(wasm, EVAL_ROOT / args.name / "val749", v749_zips, workers=args.workers)
        print(
            f"[{args.name}] val749({len(v749_zips)}): ok={s_v7['n_ok']}/{len(v749_zips)} mean={s_v7['mean_ate']:.3f} med={s_v7['median_ate']:.3f} >3m={s_v7['gt3m']} max_fuel={s_v7['max_fuel']:,}"
        )


if __name__ == "__main__":
    main()
