"""Calibration table: DECODED (release payloads, quantized) vs INJECTED values for every measurement, plus the decoder's
reliability verdicts. Input: calib_r9.py --json dump.      python3 caltab.py ROWS.json"""
import json, sys
import numpy as np

rows = json.load(open(sys.argv[1]))
cal = [r for r in rows if "truth" in r]
syn = [r for r in rows if "truth" not in r]
TR = json.load(open(__import__("os").path.expanduser("~/data/r9test/truth.json")))


def stat(v):
    v = np.array(v, float)
    return f"n={len(v):2d} bias {v.mean():+.4g} rms {np.sqrt(np.mean(v ** 2)):.4g} max|err| {np.abs(v).max():.4g}" if len(v) else "n=0"


print("== timing / geometry (decoded fields; truth lag includes the causal low-pass group delay)")
print(f"{'episode':15s} {'N':>5s} {'lag inj':>7s} {'E':>7s} {'L':>7s} {'spread':>6s} {'sig':>5s} {'rs inj':>6s} {'rs E':>6s} {'k1 inj':>6s} {'k1 E':>6s} {'k1 L':>6s} {'m inj':>6s} {'mY E':>6s} {'mY L':>6s}  verdict")
cnt = {"ok": 0, "flagged": 0, "WRONG": 0}
errs = {k: [] for k in ("lag_ok", "lag_all", "rs_ok", "k1_ok", "k1L_lowpar", "m_lowpar")}
for r in cal:
    t, d = r["truth"], r["dec"]
    ti, ge, vv = d.get("timing", {}), d.get("geometry", {}), d.get("verdict_values", {})
    tr = TR[r["name"]]
    m_inj = 1 / tr.get("gscale", 1.0) - 1
    verdict = d.get("timing_verdict", "")
    lag = 1000 * t["lag"]
    if "lag_ms" in vv:
        good = abs(vv["lag_ms"] - lag) <= vv["lag_unc_ms"]
        cnt["ok" if good else "WRONG"] += 1
        errs["lag_ok"].append(vv["lag_ms"] - lag)
        errs["rs_ok"].append(vv["rs_ms"] - 1000 * t["rho"])
        errs["k1_ok"].append(ge["k1_E"] - t["k1"])
        tag = "ok" if good else "WRONG"
    else:
        cnt["flagged"] += 1
        tag = "flagged"
    if ti:
        errs["lag_all"].append(ti["imu_lag_ms_E"] - lag)
    if ti and ti["flow_fit_sigma_px160"] < 0.15:
        errs["k1L_lowpar"].append(ge["k1_L"] - t["k1"])
        errs["m_lowpar"].append(ge["m_yaw_L"] - m_inj)
    print(f"{r['name']:15s} {r['N']:5d} {lag:7.1f} {ti.get('imu_lag_ms_E', 0):7.2f} {ti.get('imu_lag_ms_L', 0):7.1f} {ti.get('lag_axis_spread_ms_E', 0):6.1f} "
          f"{ti.get('flow_fit_sigma_px160', 0):5.3f} {1000 * t['rho']:6.0f} {ti.get('rs_readout_ms_E', 0):6.1f} {t['k1']:+6.2f} {ge.get('k1_E', 0):+6.3f} "
          f"{ge.get('k1_L', 0):+6.3f} {m_inj:+6.3f} {ge.get('m_yaw_E', 0):+6.3f} {ge.get('m_yaw_L', 0):+6.3f}  {tag}: {verdict[:60]}")
print(f"\nverdict outcomes: {cnt}  (ok = reported value within its stated uncertainty; WRONG = reported reliable but outside)")
for k, v in errs.items():
    print(f"  {k:12s} {stat(v)}")
print("\n== default-config synthetic flights (truth: no injected effect; sim timing unknown, nominally 0)")
for r in syn:
    d = r["dec"]
    print(f"  {r['name']:32s} checks {'OK' if all(d['checks'].values()) else 'FAIL'}  {d.get('timing_verdict')}")

print("\n== IMU spectrum / interpolation (decoded)")
for r in cal:
    t, d = r["truth"], r["dec"]
    md, ia = d.get("imu_periodicity_firsthalf", {}), d.get("imu_spectrum", {})
    print(f"  {r['name']:15s} {t['imu']:22s} gyro {list(md.get('gyro_periodicity', {}).values())} accel {list(md.get('accel_periodicity', {}).values())} "
          f"smooth {md.get('gyro_smooth_ratio')}  gyro haar {['%.2g' % v for v in ia.get('gyro_haar_energy', {}).values()]}")
print("\n== image softness (decoded)")
for r in cal:
    t, d = r["truth"], r["dec"]
    x2, x3, x4 = d.get("gravity_softness_x2", {}), d.get("startgyro_softness_x3", {}), d.get("softness_x4", {})
    print(f"  {r['name']:15s} {t['img']:12s} blk {x2.get('blockiness_x')}/{x4.get('blockiness_y')} parity {x4.get('parity_x_log2')}/{x4.get('parity_y_log2')} "
          f"msr {x4.get('msr_1_2')},{x3.get('msr_2_4')},{x4.get('msr_4_8')} chroma {x4.get('chroma_msr_1_2')}")
print("\n== dropped frames (decoded vs injected: count / longest burst / min gap between runs) and mean Y")
for r in cal:
    t, wh = r["truth"], r["dec"].get("whole_episode", {})
    print(f"  {r['name']:15s} inj {t['ndup']}/{t['burst']}/{t['mingap']}  dec {wh.get('dup_frames')}/{wh.get('longest_dup_burst')}/{wh.get('min_gap_between_dup_runs')}  Y {wh.get('Y_mean')}")
print("\n== gravity direction / start gyro (decoded - truth)")
g, gm = [], []
for r in cal:
    t, x2, x3 = r["truth"], r["dec"].get("gravity_softness_x2", {}), r["dec"].get("startgyro_softness_x3", {})
    g += [x2["g_dir_y"] - t["g_dir"][1], x2["g_dir_z"] - t["g_dir"][2]]
    gm += [x3["gyro_mean_1s"][i] - t["gyro1s"][i] for i in range(3)]
print(f"  gravity dir y/z: {stat(g)}\n  gyro mean 0..19: {stat(gm)}")
print("\n== scene (decoded)")
for r in cal:
    sc = r["dec"].get("scene", {})
    print(f"  {r['name']:15s} resid flow px/frame {sc.get('resid_flow_rms_px320_by_band')} corners {sc.get('corner_px_per_frame')} occ {sc.get('corner_occupancy')} "
          f"edges {sc.get('edge_hist_0_45_90')} grad {sc.get('grad_energy_160')}")
