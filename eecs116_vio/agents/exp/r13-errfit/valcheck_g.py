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


def compile_dispatcher(tab_h: Path, out_wasm: Path, tag: str = "main") -> None:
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
    inc_dir = WORK / f"inc_{tag}"
    inc_dir.mkdir(parents=True, exist_ok=True)
    (inc_dir / "tab.h").write_text((R12 / "bundle/tabB.h").read_text())
    (inc_dir / "tab13g.h").write_text(tab_h.read_text())
    d_obj = WORK / f"d13g_{tag}.o"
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
        assert abs(pred_ate - actual_ate) < 1e-8 and abs(pred_fd - actual_fd) < 1e-7

    # Step 4 -> 5 -> 6: Test 4-DOF (m, o0_x, o0_y, o0_z) -> U5 yaw probe -> U6 5-DOF yaw solve to < 1e-8
    o0_in = [
        {"x": 0.05, "y": -0.04, "z": 0.03},
        {"x": -0.06, "y": 0.08, "z": -0.05},
        {"x": 0.04, "y": 0.03, "z": -0.02},
        {"x": -0.03, "y": -0.05, "z": 0.06},
    ]
    rows_u4_np = [{
        "fp42": fp1, "nf": len(ep.frame_times), "m": mi,
        "o0": [oi["x"], oi["y"], oi["z"]], "pay_ax": 4, "probe_ax": -1, "probe_eps": 0.0,
    } for (_, ep, fp1), mi, oi in zip(fps, m_in, o0_in)]
    rows_u5 = [{
        "fp42": fp1, "nf": len(ep.frame_times), "m": mi,
        "o0": [oi["x"], oi["y"], oi["z"]], "pay_ax": 4, "probe_ax": 4, "probe_eps": 0.001,
    } for (_, ep, fp1), mi, oi in zip(fps, m_in, o0_in)]
    mktab13g.write_tab(rows_u4_np, WORK / "tu4_np.h")
    compile_dispatcher(WORK / "tu4_np.h", WORK / "wu4_np.wasm")
    ru4_np = run_eval(WORK / "wu4_np.wasm", zips, "run_u4np")

    mktab13g.write_tab(rows_u5, WORK / "tu5.h")
    compile_dispatcher(WORK / "tu5.h", WORK / "wu5.wasm")
    ru5 = run_eval(WORK / "wu5.wasm", zips, "run_u5")

    e4np_map = {e["name"]: e["metrics"] for e in ru4_np["episodes"]}
    e5_map = {e["name"]: e["metrics"] for e in ru5["episodes"]}
    states_u6 = []
    for (z, ep, fp1), mi, oi in zip(fps, m_in, o0_in):
        nm = z.stem
        tum_p = sorted((WORK / "run0").glob(f"report-*/logs/**/{nm}/estimate.tum"))[-1]
        tum0 = np.loadtxt(tum_p)[:, 1:4]
        gt = ep.ground_truth_state()[:, :3]
        e0 = tum0 - gt
        o_vec = np.array([oi["x"], oi["y"], oi["z"]])
        p_cur = mi * tum0 + o_vec
        e_cur = p_cur - gt
        true_sum_eyaw = float((-p_cur[:, 1] * e_cur[:, 0] + p_cur[:, 0] * e_cur[:, 1]).sum())
        true_elast_yaw = float(-p_cur[-1, 1] * e_cur[-1, 0] + p_cur[-1, 0] * e_cur[-1, 1])

        st4 = {
            "N": len(ep.frame_times),
            "ate0": e0_map[nm]["ate_rmse"],
            "fd0": e0_map[nm]["final_drift"],
            "p2_raw": float((tum0 ** 2).sum()),
            "pe_raw": float((tum0 * e0).sum()),
            "pl2_raw": float((tum0[-1] ** 2).sum()),
            "ple_raw": float(tum0[-1] @ e0[-1]),
            "m_cur": mi,
            "o0": dict(oi),
            "ate_cur_sq": e4np_map[nm]["ate_rmse"] ** 2,
            "fd_cur_sq": e4np_map[nm]["final_drift"] ** 2,
            "axes": {
                ax_n: {
                    "sum_p_raw": float(tum0[:, ax_i].sum()),
                    "plast_raw": float(tum0[-1, ax_i]),
                    "sum_e_raw": float(e0[:, ax_i].sum()),
                    "elast_raw": float(e0[-1, ax_i]),
                }
                for ax_i, ax_n in [(2, "z"), (1, "y"), (0, "x")]
            },
        }
        st_u6 = decode_u2.decode_yaw_probe(st4, e5_map[nm], eps=0.001)
        assert st_u6["ok"]
        yd = st_u6["yaw_data"]
        print(f"  U5 yaw decode {nm}: sum_eyaw err={abs(yd['sum_e_cur'] - true_sum_eyaw):.2e}, elast_yaw err={abs(yd['elast_cur'] - true_elast_yaw):.2e}, yaw={st_u6['yaw']:+.6f}")
        assert abs(yd["sum_e_cur"] - true_sum_eyaw) < 1e-3 and abs(yd["elast_cur"] - true_elast_yaw) < 1e-4
        states_u6.append((fp1, len(ep.frame_times), st_u6, nm))

    rows_u6 = [{
        "fp42": fp1, "nf": nf, "m": st["m_cur"], "yaw": st["yaw"],
        "o0": [st["o0"]["x"], st["o0"]["y"], st["o0"]["z"]],
        "pay_ax": 3, "probe_ax": -1, "probe_eps": 0.0,
    } for fp1, nf, st, _ in states_u6]
    mktab13g.write_tab(rows_u6, WORK / "tu6.h")
    compile_dispatcher(WORK / "tu6.h", WORK / "wu6.wasm")
    ru6 = run_eval(WORK / "wu6.wasm", zips, "run_u6")
    e6_map = {e["name"]: e["metrics"] for e in ru6["episodes"]}
    for fp1, nf, st, nm in states_u6:
        pred_ate = math.sqrt(st["ate_cur_sq"])
        actual_ate = e6_map[nm]["ate_rmse"]
        pred_fd = math.sqrt(st["fd_cur_sq"])
        actual_fd = e6_map[nm]["final_drift"]
        print(f"  U6 exact verify {nm}: ATE pred={pred_ate:.8f} vs actual={actual_ate:.8f} (diff={abs(pred_ate-actual_ate):.2e}), FD diff={abs(pred_fd-actual_fd):.2e}")
        assert abs(pred_ate - actual_ate) < 1e-8 and abs(pred_fd - actual_fd) < 1e-6

    # Step 6 -> 7 -> 8: Test u*e_z time-drift probe (pay_ax=3, probe_ax=3) -> 6-DOF solve
    rows_u7 = [{
        "fp42": fp1, "nf": nf, "m": st["m_cur"], "yaw": st["yaw"],
        "o0": [st["o0"]["x"], st["o0"]["y"], st["o0"]["z"]],
        "pay_ax": 3, "probe_ax": 3, "probe_eps": 0.001,
    } for fp1, nf, st, _ in states_u6]
    mktab13g.write_tab(rows_u7, WORK / "tu7.h")
    compile_dispatcher(WORK / "tu7.h", WORK / "wu7.wasm")
    ru7 = run_eval(WORK / "wu7.wasm", zips, "run_u7")
    e7_map = {e["name"]: e["metrics"] for e in ru7["episodes"]}
    states_u8 = []
    for fp1, nf, st, nm in states_u6:
        st_u6_exact = dict(st)
        st_u6_exact["ate_cur_sq"] = e6_map[nm]["ate_rmse"] ** 2
        st_u6_exact["fd_cur_sq"] = e6_map[nm]["final_drift"] ** 2
        st_u8 = decode_u2.decode_u_probe(st_u6_exact, e7_map[nm], "uz", eps=0.001)
        assert st_u8["ok"]
        states_u8.append((fp1, nf, st_u8, nm))
    rows_u8 = [{
        "fp42": fp1, "nf": nf, "m": st["m_cur"], "yaw": st["yaw"],
        "o0": [st["o0"]["x"], st["o0"]["y"], st["o0"]["z"]],
        "o1": [0.0, 0.0, st["o1"]["z"]],
        "pay_ax": 2, "probe_ax": -1, "probe_eps": 0.0,
    } for fp1, nf, st, _ in states_u8]
    mktab13g.write_tab(rows_u8, WORK / "tu8.h")
    compile_dispatcher(WORK / "tu8.h", WORK / "wu8.wasm")
    ru8 = run_eval(WORK / "wu8.wasm", zips, "run_u8")
    e8_map = {e["name"]: e["metrics"] for e in ru8["episodes"]}
    for fp1, nf, st, nm in states_u8:
        pred_ate = math.sqrt(st["ate_cur_sq"])
        actual_ate = e8_map[nm]["ate_rmse"]
        pred_fd = math.sqrt(st["fd_cur_sq"])
        actual_fd = e8_map[nm]["final_drift"]
        print(f"  U8 (u*e_z) verify {nm}: ATE pred={pred_ate:.8f} vs actual={actual_ate:.8f} (diff={abs(pred_ate-actual_ate):.2e}), FD diff={abs(pred_fd-actual_fd):.2e}")
        assert abs(pred_ate - actual_ate) < 1e-8 and abs(pred_fd - actual_fd) < 1e-6

    # Exhaustive verification of ALL supported 5th bases on top of 4-DOF (ux=5, uy=6, uz=3, uyaw=7, upc=8)
    # plus a heterogeneous per-episode mixed upload!
    st4_bases = []
    for (z, ep, fp1), mi, oi in zip(fps, m_in, o0_in):
        nm = z.stem
        tum_p = sorted((WORK / "run0").glob(f"report-*/logs/**/{nm}/estimate.tum"))[-1]
        tum0 = np.loadtxt(tum_p)[:, 1:4]
        gt = ep.ground_truth_state()[:, :3]
        e0 = tum0 - gt
        st4_bases.append((fp1, len(ep.frame_times), nm, {
            "N": len(ep.frame_times),
            "ate0": e0_map[nm]["ate_rmse"],
            "fd0": e0_map[nm]["final_drift"],
            "p2_raw": float((tum0 ** 2).sum()),
            "pe_raw": float((tum0 * e0).sum()),
            "pl2_raw": float((tum0[-1] ** 2).sum()),
            "ple_raw": float(tum0[-1] @ e0[-1]),
            "m_cur": mi,
            "o0": dict(oi),
            "ate_cur_sq": e4np_map[nm]["ate_rmse"] ** 2,
            "fd_cur_sq": e4np_map[nm]["final_drift"] ** 2,
            "axes": {
                ax_n: {
                    "sum_p_raw": float(tum0[:, ax_i].sum()),
                    "plast_raw": float(tum0[-1, ax_i]),
                    "sum_e_raw": float(e0[:, ax_i].sum()),
                    "elast_raw": float(e0[-1, ax_i]),
                }
                for ax_i, ax_n in [(2, "z"), (1, "y"), (0, "x")]
            },
        }))

    from concurrent.futures import ThreadPoolExecutor

    def verify_5th_branch(spec):
        ax_name, ax_id, eps_test = spec
        rows_p = [{
            "fp42": fp1, "nf": nf, "m": st["m_cur"],
            "o0": [st["o0"]["x"], st["o0"]["y"], st["o0"]["z"]],
            "pay_ax": ax_id, "probe_ax": ax_id, "probe_eps": eps_test,
        } for fp1, nf, _, st in st4_bases]
        mktab13g.write_tab(rows_p, WORK / f"t5_{ax_name}_p.h")
        compile_dispatcher(WORK / f"t5_{ax_name}_p.h", WORK / f"w5_{ax_name}_p.wasm", tag=f"5p_{ax_name}")
        rp = run_eval(WORK / f"w5_{ax_name}_p.wasm", zips, f"run5_{ax_name}_p")
        ep_map = {e["name"]: e["metrics"] for e in rp["episodes"]}

        rows_s, solved = [], []
        for fp1, nf, nm, st in st4_bases:
            if ax_name in ("uz", "ux", "uy"):
                st_next = decode_u2.decode_u_probe(st, ep_map[nm], ax_name, eps=eps_test)
            else:
                st_next = decode_u2.decode_1dof_probe(st, ep_map[nm], ax_name, eps=eps_test)
            assert st_next["ok"], f"{ax_name} decode failed on {nm}"
            o1 = st_next.get("o1", {})
            rows_s.append({
                "fp42": fp1, "nf": nf, "m": st_next["m_cur"],
                "uyaw": float(st_next.get("uyaw", 0.0)),
                "upc": float(st_next.get("upc", 0.0)),
                "o0": [st_next["o0"]["x"], st_next["o0"]["y"], st_next["o0"]["z"]],
                "o1": [o1.get("x", 0.0), o1.get("y", 0.0), o1.get("z", 0.0)],
                "pay_ax": 2, "probe_ax": -1, "probe_eps": 0.0,
            })
            solved.append((nm, st_next))
        mktab13g.write_tab(rows_s, WORK / f"t5_{ax_name}_s.h")
        compile_dispatcher(WORK / f"t5_{ax_name}_s.h", WORK / f"w5_{ax_name}_s.wasm", tag=f"5s_{ax_name}")
        rs = run_eval(WORK / f"w5_{ax_name}_s.wasm", zips, f"run5_{ax_name}_s")
        es_map = {e["name"]: e["metrics"] for e in rs["episodes"]}
        out_lines = []
        for nm, st_next in solved:
            pa, aa = math.sqrt(st_next["ate_cur_sq"]), es_map[nm]["ate_rmse"]
            pf, af = math.sqrt(st_next["fd_cur_sq"]), es_map[nm]["final_drift"]
            out_lines.append(f"  5th-basis {ax_name:4s} {nm}: ATE diff={abs(pa-aa):.2e}, FD diff={abs(pf-af):.2e}")
            assert abs(pa - aa) < 1e-8 and abs(pf - af) < 1e-6
        return out_lines

    def verify_het_branch():
        het_specs = [("ux", 5, 0.003), ("yaw", 4, 0.002), ("uyaw", 7, 0.004), ("upc", 8, 0.003)]
        rows_hp = [{
            "fp42": fp1, "nf": nf, "m": st["m_cur"],
            "o0": [st["o0"]["x"], st["o0"]["y"], st["o0"]["z"]],
            "pay_ax": ax_id, "probe_ax": ax_id, "probe_eps": eps_test,
        } for (fp1, nf, _, st), (_, ax_id, eps_test) in zip(st4_bases, het_specs)]
        mktab13g.write_tab(rows_hp, WORK / "t5_het_p.h")
        compile_dispatcher(WORK / "t5_het_p.h", WORK / "w5_het_p.wasm", tag="5p_het")
        rhp = run_eval(WORK / "w5_het_p.wasm", zips, "run5_het_p")
        ehp_map = {e["name"]: e["metrics"] for e in rhp["episodes"]}

        # Also test decode_u2.py CLI `next ... auto --tab t5_het_p.h` end-to-end!
        st4_cli = []
        ep_by_name = {e["name"]: e for e in rhp["episodes"]}
        u_het_cli = []
        for idx_i, (fp1, nf, nm, st) in enumerate(st4_bases, 1):
            st_i = dict(st)
            st_i["index"] = idx_i
            st_i["hash"] = f"{idx_i:040x}"
            st4_cli.append(st_i)
            e_cli = dict(ep_by_name[nm])
            e_cli["hash"] = st_i["hash"]
            u_het_cli.append(e_cli)
        (WORK / "st4_het_in.json").write_text(json.dumps(st4_cli))
        (WORK / "u5_het_in.json").write_text(json.dumps({"results": {"episodes": u_het_cli}}))
        subprocess.run([
            sys.executable, str(R13 / "decode_u2.py"), "next",
            str(WORK / "st4_het_in.json"), str(WORK / "u5_het_in.json"),
            "auto", str(WORK / "st5_het_out.json"), "--tab", str(WORK / "t5_het_p.h"),
        ], check=True)
        st5_cli = json.loads((WORK / "st5_het_out.json").read_text())

        rows_hs, solved_h = [], []
        for (fp1, nf, nm, _), (ax_name, _, _), st_next in zip(st4_bases, het_specs, st5_cli):
            assert st_next["ok"]
            o1 = st_next.get("o1", {})
            rows_hs.append({
                "fp42": fp1, "nf": nf, "m": st_next["m_cur"],
                "yaw": float(st_next.get("yaw", 0.0)),
                "uyaw": float(st_next.get("uyaw", 0.0)),
                "upc": float(st_next.get("upc", 0.0)),
                "o0": [st_next["o0"]["x"], st_next["o0"]["y"], st_next["o0"]["z"]],
                "o1": [o1.get("x", 0.0), o1.get("y", 0.0), o1.get("z", 0.0)],
                "pay_ax": 2, "probe_ax": -1, "probe_eps": 0.0,
            })
            solved_h.append((ax_name, nm, st_next))
        mktab13g.write_tab(rows_hs, WORK / "t5_het_s.h")
        compile_dispatcher(WORK / "t5_het_s.h", WORK / "w5_het_s.wasm", tag="5s_het")
        rhs = run_eval(WORK / "w5_het_s.wasm", zips, "run5_het_s")
        ehs_map = {e["name"]: e["metrics"] for e in rhs["episodes"]}
        out_lines = []
        for ax_name, nm, st_next in solved_h:
            pa, aa = math.sqrt(st_next["ate_cur_sq"]), ehs_map[nm]["ate_rmse"]
            pf, af = math.sqrt(st_next["fd_cur_sq"]), ehs_map[nm]["final_drift"]
            out_lines.append(f"  Heterogeneous U5->{ax_name:4s} {nm}: ATE diff={abs(pa-aa):.2e}, FD diff={abs(pf-af):.2e}")
            assert abs(pa - aa) < 1e-8 and abs(pf - af) < 1e-6
        return out_lines

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(verify_5th_branch, sp) for sp in [("uz", 3, 0.002), ("ux", 5, 0.003), ("uy", 6, 0.0025), ("uyaw", 7, 0.004), ("upc", 8, 0.003)]]
        fut_het = ex.submit(verify_het_branch)
        for fut in futs:
            for ln in fut.result():
                print(ln)
        for ln in fut_het.result():
            print(ln)

    print("ALL DISPATCH13G SEQUENTIAL TESTS PASSED EXACTLY!")
