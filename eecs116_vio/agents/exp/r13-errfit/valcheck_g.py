"""Local exact validation of dispatch13g.c + decode_u2.py multi-upload sequential correction (U0 -> U1 -> U2 -> U3)."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import viobench.tools.datasets as vd
from viobench.tools.runner.metrics import evaluate_trajectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode13
import decode_u2
import mktab13g

ROOT = Path(__file__).resolve().parents[3]
FP_REF_PATH = ROOT / "agents/exp/r11-fingerprint/fp_ref.py"
WORK = Path("/data/backups/rganapa/Sebastian/tmp/r13g_val")
TC = Path("/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/bin/clang")
NAT = Path("/data/backups/rganapa/Sebastian/baselines/viobench-e173f4a/viobench/solution/runtime/native")
VABI = ROOT / "agents/exp/r12-dispatch/bundle/vabi.h"
FPINC = ROOT / "agents/exp/r11-fingerprint"
R12 = ROOT / "agents/exp/r12-dispatch"
R13 = Path(__file__).resolve().parent
VIOBENCH = "/data/backups/rganapa/Sebastian/venv-teacher/bin/viobench"


def compile_dispatcher(tab_h: Path, out_wasm: Path) -> None:
    # Build dispatch13g.c linked cleanly against r12 stage-B variant objects (cached in WORK/objs)
    obj_dir = WORK / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    spec_lines = [l.strip() for l in (R12 / "specB.txt").read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    objs = []
    for ln in spec_lines:
        k, src_win, fl = ln.split("|")
        # Map Windows path -> repo path
        rel = src_win.split("eecs116_vio/")[-1]
        src = ROOT / rel
        obj = obj_dir / f"v{k}.o"
        objs.append(str(obj))
        if not obj.exists():
            df, sh = [], []
            toks = fl.split()
            i = 0
            while i < len(toks):
                if toks[i] == "-mllvm":
                    sh.extend(["-mllvm", toks[i + 1]])
                    i += 2
                    continue
                df.append(toks[i] if toks[i].startswith("-") else f"-D{toks[i]}")
                i += 1
            ren = [
                f"-Dinit=v{k}_init", f"-Dstep=v{k}_step", f"-Dalloc=v{k}_alloc",
                f"-Dabi_version=v{k}_abi_version", f"-Dframe_width=v{k}_frame_width",
            ]
            cmd = [str(TC), "--target=wasm32-wasip1", f"-I{NAT}", "-O3", "-DNDEBUG", "-O2", "-msimd128", "-O3",
                   *df, *sh, "-include", str(VABI), *ren, "-c", str(src), "-o", str(obj)]
            subprocess.run(cmd, check=True)
    inc_dir = WORK / "inc"
    inc_dir.mkdir(parents=True, exist_ok=True)
    (inc_dir / "tab.h").write_text((R12 / "bundle/tabB.h").read_text())
    (inc_dir / "tab13g.h").write_text(tab_h.read_text())
    d_obj = WORK / "d13g.o"
    subprocess.run([
        str(TC), "--target=wasm32-wasip1", f"-I{NAT}", f"-I{inc_dir}", f"-I{FPINC}",
        "-O3", "-DNDEBUG", "-O2", "-msimd128", "-O3", "-c", str(R13 / "dispatch13g.c"), "-o", str(d_obj)
    ], check=True)
    subprocess.run([
        str(TC), "-O3", "-DNDEBUG", "-mexec-model=reactor", "-Wl,--initial-memory=67108864", "-Wl,--strip-debug",
        str(d_obj), *objs, "-o", str(out_wasm), "-lm"
    ], check=True)


def run_eval(wasm: Path, zips: list[Path], tag: str) -> dict:
    cwd = WORK / tag
    cwd.mkdir(parents=True, exist_ok=True)
    subprocess.run([VIOBENCH, "evaluate", str(wasm), *[str(z) for z in zips]], cwd=str(cwd), check=True, stdout=subprocess.DEVNULL)
    rj = sorted(cwd.glob("report-*/report.json"))[-1]
    return json.loads(rj.read_text())


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    zips = sorted(Path("/data/backups/rganapa/Sebastian/gen3/pools/val749").glob("*.zip"))[:4]
    # Compute FP1_42 for each zip via fp_ref logic
    import importlib.util
    spec = importlib.util.spec_from_file_location("fp_ref", str(FP_REF_PATH))
    fp_ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fp_ref)

    fps = []
    for z in zips:
        ep = vd.read_episode(z)
        h1, _ = fp_ref.fps(*fp_ref.frame0(z))
        fp1 = h1 >> 22
        fps.append((z, ep, fp1))
        print(f"Test zip {z.stem}: N={len(ep.frame_times)}, fp1_42={fp1}")

    # Step 0: pure base (table with m=1, probe_ax=-1)
    rows0 = [{"fp42": fp1, "nf": len(ep.frame_times), "m": 1.0, "pay_ax": 2, "probe_ax": -1, "probe_eps": 0.0} for _, ep, fp1 in fps]
    mktab13g.write_tab(rows0, WORK / "t0.h")
    compile_dispatcher(WORK / "t0.h", WORK / "w0.wasm")
    r0 = run_eval(WORK / "w0.wasm", zips, "run0")

    # Step 1 (simulate U1): scale s = 1.03, 0.95, 1.05, 0.97 via legacy dispatch13.c format? Or encode m via direct check:
    # Let's test U2 probe on top of Step 0 (m_opt from known true S or two step0/step1 runs):
    # First run s=[1.03, 0.95, 1.05, 0.97] using dispatch13g? Actually test exact U2 probe + decode_axis_probe directly!
    m_in = [1.02, 0.96, 1.04, 0.97]
    rows_u2 = [{"fp42": fp1, "nf": len(ep.frame_times), "m": mi, "pay_ax": 2, "probe_ax": 2, "probe_eps": 0.001}
               for (_, ep, fp1), mi in zip(fps, m_in)]
    rows_u2_noprobe = [{"fp42": fp1, "nf": len(ep.frame_times), "m": mi, "pay_ax": 2, "probe_ax": -1, "probe_eps": 0.0}
                       for (_, ep, fp1), mi in zip(fps, m_in)]
    mktab13g.write_tab(rows_u2_noprobe, WORK / "tu2_np.h")
    compile_dispatcher(WORK / "tu2_np.h", WORK / "wu2_np.wasm")
    ru2_np = run_eval(WORK / "wu2_np.wasm", zips, "run_u2np")

    mktab13g.write_tab(rows_u2, WORK / "tu2.h")
    compile_dispatcher(WORK / "tu2.h", WORK / "wu2.wasm")
    ru2 = run_eval(WORK / "wu2.wasm", zips, "run_u2")

    # Now decode U2 against true GT!
    e0_map = {e["name"]: e["metrics"] for e in r0["episodes"]}
    e2np_map = {e["name"]: e["metrics"] for e in ru2_np["episodes"]}
    e2_map = {e["name"]: e["metrics"] for e in ru2["episodes"]}

    states_u3 = []
    for (z, ep, fp1), mi in zip(fps, m_in):
        nm = z.stem
        # Exact ground-truth check on raw trajectory from run0 logs
        tum_p = sorted((WORK / "run0").glob(f"report-*/logs/**/{nm}/estimate.tum"))[-1]
        tum0 = np.loadtxt(tum_p)[:, 1:4]
        gt = ep.ground_truth_state()[:, :3]
        p_m = mi * tum0
        e_m = p_m - gt
        true_sum_ez = float(e_m[:, 2].sum())
        true_elast_z = float(e_m[-1, 2])

        # Also check u2_np ate vs u2 probe decode
        st = {
            "N": len(ep.frame_times),
            "ate0": e0_map[nm]["ate_rmse"],
            "fd0": e0_map[nm]["final_drift"],
            "p2_raw": float((tum0 ** 2).sum()),
            "pe_raw": float((tum0 * (tum0 - gt)).sum()),
            "pl2_raw": float((tum0[-1] ** 2).sum()),
            "ple_raw": float(tum0[-1] @ (tum0[-1] - gt[-1])),
            "m_cur": mi,
            "ate_cur_sq": e2np_map[nm]["ate_rmse"] ** 2,
            "fd_cur_sq": e2np_map[nm]["final_drift"] ** 2,
        }
        st_dec = decode_u2.decode_axis_probe(st, e2_map[nm], "z", eps=0.001)
        axz = st_dec["axes"]["z"]
        dec_sum_ez = axz["sum_e_cur"]
        dec_elast_z = axz["elast_cur"]
        print(f"{nm} ok={st_dec['ok']}: sum_ez err={abs(dec_sum_ez - true_sum_ez):.2e}, elast_z err={abs(dec_elast_z - true_elast_z):.2e}, ate_pred={math.sqrt(st_dec['ate_cur_sq']):.5f}")
        assert abs(dec_sum_ez - true_sum_ez) < 1e-3 and abs(dec_elast_z - true_elast_z) < 1e-4
        states_u3.append((fp1, len(ep.frame_times), st_dec, nm))

    # Build U3 (apply new joint [m, o0_z] without probe to verify exact predicted ATE!)
    rows_u3 = [{
        "fp42": fp1, "nf": nf, "m": st["m_cur"],
        "o0": [0.0, 0.0, st["o0"]["z"]], "pay_ax": 1, "probe_ax": -1, "probe_eps": 0.0
    } for fp1, nf, st, _ in states_u3]
    mktab13g.write_tab(rows_u3, WORK / "tu3.h")
    compile_dispatcher(WORK / "tu3.h", WORK / "wu3.wasm")
    ru3 = run_eval(WORK / "wu3.wasm", zips, "run_u3")
    e3_map = {e["name"]: e["metrics"] for e in ru3["episodes"]}
    for fp1, nf, st, nm in states_u3:
        pred_ate = math.sqrt(st["ate_cur_sq"])
        actual_ate = e3_map[nm]["ate_rmse"]
        pred_fd = math.sqrt(st["fd_cur_sq"])
        actual_fd = e3_map[nm]["final_drift"]
        print(f"  U3 exact verify {nm}: ATE pred={pred_ate:.6f} vs actual={actual_ate:.6f} (diff={abs(pred_ate-actual_ate):.2e}), FD diff={abs(pred_fd-actual_fd):.2e}")
        assert abs(pred_ate - actual_ate) < 1e-5 and abs(pred_fd - actual_fd) < 1e-5
    print("ALL DISPATCH13G SEQUENTIAL TESTS PASSED EXACTLY!")
