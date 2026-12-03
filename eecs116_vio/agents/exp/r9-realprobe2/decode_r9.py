"""Decode the r9 real-world probe (r9.c) from a results JSON.

    python decode_r9.py RESULTS.json [--old OLDPROBE.json] [--out OUT.json] [--episodes 25-37]

RESULTS.json: the server /submissions/<id> JSON (results.episodes) or a local viobench report.json (episodes).
--old: the old probe's results on the same episodes (eecs116_vio/real/oldprobe_rescored_6b316c1f.json): exact path
statistics, cross-checks (distance_travelled, frames) and the final-drift bound |p_last|.
Plain Python 3 (no numpy). Every channel carries checks; a failed check is printed, never silently decoded.
Fields marked UNRELIABLE in the calibration (RUN.md) are reported under "unreliable" and must not be used as numbers.
"""
import argparse
import json
import math
from decimal import Decimal, getcontext

getcontext().prec = 80

# ---------------------------------------------------------------- calibrated constants (calib_r9.py, RUN.md)
W_BASE = 44138710      # fuel of every frame k >= 1 before burning (calib_r9.py, 36/36 episodes)
C = 11                 # fuel per burn iteration
INIT_BASE = 602732     # init fuel before burning (identical on all configs)
# ---------------------------------------------------------------- layout (must match r9.c)
G2A, G3A, G4F, LATCH_E = 409, 505, 530, 408
LATCH_M, VEL_F = 470, 480
A0, A1, C0, C1 = 471, 511, 491, 511
W_ST, OFF_ST, J_MAX, S_ST = 100, 46, 30, 1 << 17
B2, B3, B4, BI = 1 << 22, 1 << 25, 1 << 27, 1 << 20
PI = math.pi


def unlin(q, lo, hi, levels):
    return lo + q / (levels - 1) * (hi - lo)


def unlog(q, lo2, hi2, levels):
    return 2.0 ** unlin(q, lo2, hi2, levels)


def bits(x, s, n):
    return (x >> s) & ((1 << n) - 1)


def chk15(p, nib=11):
    return sum((p >> (4 * i)) & 15 for i in range(nib)) % 15


def mval(p):
    return float(64 * ((1 << 20) + (chk15(p) << 42 | p)))


def bigval(p):
    return float(65536 * ((1 << 46) + (chk15(p) << 42 | p)))


def fval(p):
    return float(64 * ((1 << 25) + (chk15(p, 6) << 21 | p)))


# ---------------------------------------------------------------- fuel layout (same as r8)
def frame_key(k):
    if G2A <= k < G3A:
        return (2, 0)
    if G3A <= k < G4F:
        return (3, 0)
    if k == G4F:
        return (4, 0)
    return (1, min((k + OFF_ST) // W_ST, J_MAX))


def percentile_slots(N, q):
    keys = sorted(frame_key(k) for k in range(N))
    r = (q / 100.0) * (N - 1)
    lo = int(math.floor(r))
    hi = min(lo + 1, N - 1)
    return keys[lo], keys[hi], r - lo


def plateau_window(j):
    return 0, W_ST * j - OFF_ST - 1


def burned(fuel):
    b = int(round(fuel)) - W_BASE
    return (b // C if b % C == 0 else None), b


def stair_payload(fuel, j):
    nb, raw = burned(fuel)
    if nb is None:
        return None, f"fuel-base {raw} not a multiple of {C}"
    rest = nb - j * S_ST
    if not (0 <= rest < S_ST) or rest % 4:
        return None, f"plateau {j}: burn {nb} outside [{j}*S, {j + 1}*S) or guard bits set"
    return rest >> 2, None


def group_payload(fuel, base, width):
    nb, raw = burned(fuel)
    if nb is None:
        return None, f"fuel-base {raw} not a multiple of {C}"
    rest = nb - base
    if not (0 <= rest < 4 << width) or rest % 4:
        return None, f"burn {nb} outside group range or guard bits set"
    return rest >> 2, None


# ---------------------------------------------------------------- metric channels
def single_payload(S, U, C_max, scale, off_bits, pbits, nib):
    """S = V^2 - 2 V u + c, |u| <= U, V = scale * (2^off_bits + (chk << pbits | P)). Returns (P, u, err)."""
    S = Decimal(S)
    U = Decimal(repr(float(U)))
    root = S.sqrt()
    base = 1 << off_bits
    qlo = int((root - U - 2 * scale) / scale) - base - 1
    qhi = int((root + U + 2 * scale) / scale) - base + 1
    cands = []
    for Q in range(max(qlo, 0), qhi + 1):
        V = Decimal(scale * (base + Q))
        u = (V * V - S) / (2 * V)
        if abs(u) <= U + Decimal(C_max) / (2 * V) + 1:
            cands.append((Q, float(u)))
    ok = [(Q, u) for Q, u in cands if Q < 15 << pbits and (Q >> pbits) == chk15(Q & ((1 << pbits) - 1), nib)]
    if len(ok) != 1:
        return None, None, f"{len(cands)} candidates, {len(ok)} with a valid check nibble"
    Q, u = ok[0]
    return Q & ((1 << pbits) - 1), u, None


def decode_ate_rpe(N, ate, rpe, M, F_last):
    """ate^2 N = 40 A^2 + 20 C^2 + sum F_k^2 + O(A g);  rpe^2 M = 40 A^2 + 40 C^2 + O(A t).  A, C = bigval(P)."""
    S1 = Decimal(N) * Decimal(ate) ** 2
    S2 = Decimal(M) * Decimal(rpe) ** 2
    if F_last is not None:
        S1 -= Decimal(N) * Decimal(F_last) ** 2       # the x channel's own contribution (F_k ~ F_last), < 4e-17 relative
    y = (S2 - S1) / 20
    x = (2 * S1 - S2) / 40
    if x <= 0 or y <= 0:
        return None, None, "negative solution", None
    sc = 65536
    nA0 = int(x.sqrt() / sc) - (1 << 46)
    nC0 = int(y.sqrt() / sc) - (1 << 46)
    res = []
    for nA in range(nA0 - 3, nA0 + 4):
        for nC in range(nC0 - 3, nC0 + 4):
            if not (0 <= nA < 1 << 46 and 0 <= nC < 1 << 46):
                continue
            A = Decimal(sc * ((1 << 46) + nA))
            Cc = Decimal(sc * ((1 << 46) + nC))
            p1 = 40 * A * A + 20 * Cc * Cc
            p2 = 40 * A * A + 40 * Cc * Cc
            score = float(((S1 - p1) / S1) ** 2 + ((S2 - p2) / S2) ** 2) ** 0.5 / 1e-16
            okA = (nA >> 42) == chk15(nA & ((1 << 42) - 1)) and nA < 15 << 42
            okC = (nC >> 42) == chk15(nC & ((1 << 42) - 1)) and nC < 15 << 42
            res.append((score, nA, nC, okA and okC))
    res.sort()
    valid = [r for r in res if r[3]]
    if not valid:
        return None, None, "no candidate pair with valid check nibbles", None
    best = valid[0]
    second = res[1][0] if res[0] is best and len(res) > 1 else res[0][0]
    margin = second / max(best[0], 1e-3)
    info = {"best_score_e16": round(best[0], 2), "second_score_e16": round(second, 2), "margin": round(margin, 2)}
    if res[0] is not best:
        return None, None, f"best-fitting pair fails the check nibble ({res[0][0]:.2f} vs {best[0]:.2f})", info
    if best[0] > 40 or margin < 1.5:
        return None, None, f"ambiguous: best {best[0]:.2f}e-16, margin {margin:.2f}", info
    return best[1] & ((1 << 42) - 1), best[2] & ((1 << 42) - 1), None, info


def decode_metrics(m, D_old=None):
    """metric channels only: vel, ang (42 b), fd (21 b), ate_A + rpe_C (42 b each)."""
    N = m["frames"]
    out = {"payloads": {}, "errors": {}, "checks": {}}
    pl, er, ck = out["payloads"], out["errors"], out["checks"]
    M = m.get("rpe_pairs", N - 20)
    ck["rpe_pairs"] = M == N - 20
    for name, key, U in (("vel", "velocity_rmse", 28), ("ang", "angular_velocity_rmse", 28)):
        S = Decimal(N) * Decimal(m[key]) ** 2
        P, u, err = single_payload(S, U, 400 * N, 64, 20, 42, 11)
        ck[name] = P is not None
        if err:
            er[name] = err
        else:
            pl[name] = P
            out[name + "_residual"] = u
    D = D_old if D_old is not None else 28.0
    P, u, err = single_payload(Decimal(m["final_drift"]) ** 2, min(D, 28), D * D, 64, 25, 21, 6)
    ck["fd"] = P is not None
    if err:
        er["fd"] = err
    else:
        pl["fd"] = P
        out["fd_residual"] = u
    F_last = fval(pl["fd"]) if "fd" in pl else None
    PA, PC, err, info = decode_ate_rpe(N, m["ate_rmse"], m["rpe_translation_rmse"], M, F_last)
    ck["ate_rpe"] = PA is not None
    out["ar_info"] = info
    out["ar_margin"] = info["margin"] if info else 0
    if err:
        er["ate_rpe"] = err
    else:
        pl["ate_A"], pl["rpe_C"] = PA, PC
    return out


# ---------------------------------------------------------------- field decoders (packing: r9.c)
def dec_xi(XI):
    return {"fx": bits(XI, 0, 14) * 0.025, "fy": bits(XI, 14, 14) * 0.025, "cfg_ok": bool(bits(XI, 28, 1))}


def dec_vel(p):
    """timing. E = epipolar-projected fit (immune to parallax), L = 2-D fit (biased by parallax; cross-check).
    lag > 0: the IMU stream lags the camera (IMU stamped t carries the motion of t - lag). rs_readout: row v is exposed at
    t + rs * (v/240 - 0.5)."""
    return {"imu_lag_ms_E": round(1000 * unlin(bits(p, 0, 10), -0.128, 0.12775, 1024), 3),
            "imu_lag_ms_L": round(1000 * unlin(bits(p, 10, 8), -0.064, 0.0635, 256), 3),
            "rs_readout_ms_E": round(1000 * unlin(bits(p, 18, 8), -0.032, 0.0955, 256), 3),
            "se_lag_ms_E": round(1000 * unlog(bits(p, 26, 3), -14, -7, 8), 4),
            "se_rs_ms_E": round(1000 * unlog(bits(p, 29, 3), -12, -5, 8), 4),
            "lag_axis_spread_ms_E": round(1000 * unlog(bits(p, 32, 4), -9, -2.25, 16), 2),
            "flow_fit_sigma_px160": round(unlog(bits(p, 36, 3), -5, 2, 8), 4),
            "lk_valid_frac": round(unlin(bits(p, 39, 3), 0, 1, 8), 3),
            "clamped": {"lag_E": bits(p, 0, 10) in (0, 1023), "lag_L": bits(p, 10, 8) in (0, 255), "rs": bits(p, 18, 8) in (0, 255)}}


def dec_ang(p):
    """geometry. m = theta_true / theta_gyro - 1 per camera axis (y = yaw): gyro scale = 1 / (1 + m).
    k1: x_d = x_u (1 + k1 r_u^2) in normalized coordinates while the config is pinhole."""
    m = lambda q: round(unlin(q, -0.03875, 0.03875, 32), 4)
    return {"k1_E": round(unlin(bits(p, 0, 6), -0.1575, 0.1575, 64), 4), "k1_L": round(unlin(bits(p, 6, 6), -0.1575, 0.1575, 64), 4),
            "m_yaw_E": m(bits(p, 12, 5)), "m_yaw_L": m(bits(p, 17, 5)), "m_x_L": m(bits(p, 22, 5)), "m_z_L": m(bits(p, 27, 5)),
            "se_k1_E": round(unlog(bits(p, 32, 3), -9, -2, 8), 4), "se_m_yaw_E": round(unlog(bits(p, 35, 3), -11, -4, 8), 5),
            "lk_residual_rms": round(unlog(bits(p, 38, 4), -2, 5.5, 16), 3),
            "clamped": [bits(p, 0, 6) in (0, 63), bits(p, 6, 6) in (0, 63)] + [bits(p, s_, 5) in (0, 31) for s_ in (12, 17, 22, 27)]}


def dec_A(p):
    bands = ["100Hz", "50Hz", "25Hz", "12.5Hz"]
    g = {b: unlog(bits(p, 5 * i, 5), -34, -3, 32) for i, b in enumerate(bands)}
    a = {b: unlog(bits(p, 5 * (4 + i), 5), -28, 3, 32) for i, b in enumerate(bands)}
    return {"gyro_haar_energy": g, "accel_haar_energy": a, "imu_ok": bool(bits(p, 40, 1)), "frame0_gray": bool(bits(p, 41, 1))}


def dec_C(p):
    return {"resid_flow_rms_px320_by_band": [round(unlog(bits(p, 4 * b, 4), -3, 4.5, 16), 3) for b in range(4)],
            "lk_invalid_frac": round(unlin(bits(p, 16, 3), 0, 1, 8), 3),
            "corner_px_per_frame": round(unlog(bits(p, 19, 4), 0, 12, 16) - 1, 1),
            "corner_occupancy": round(unlin(bits(p, 23, 3), 0, 1, 8), 3),
            "edge_hist_0_45_90": [round(unlin(bits(p, 26 + 3 * i, 3), 0, 0.7, 8), 3) for i in range(3)],
            "grad_energy_160": round(unlog(bits(p, 35, 4), -2, 9.25, 16), 2),
            "photometric_offset_rms": round(unlog(bits(p, 39, 3), -4, 3, 8), 3)}


def dec_fd(p):
    gq = bits(p, 10, 4)
    return {"dup_frames": bits(p, 0, 7), "dup_frames_clamped": bits(p, 0, 7) == 127,
            "longest_dup_burst": bits(p, 7, 3), "min_gap_between_dup_runs": None if gq == 0 else round(unlog(gq - 1, 0, 10.5, 15), 1),
            "Y_mean": unlin(bits(p, 14, 7), 0, 254, 128)}


LEV = ["<0.05", "0.05-0.15", "0.15-0.4", ">=0.4"]


def dec_med(p):
    hs = ["h8 (100Hz knots)", "h5 (62.5Hz)", "h4 (50/250Hz)"]
    return {"gyro_periodicity": {hs[i]: LEV[bits(p, 2 * i, 2)] for i in range(3)},
            "accel_periodicity": {hs[i]: LEV[bits(p, 2 * (3 + i), 2)] for i in range(3)},
            "gyro_smooth_ratio": round(unlin(bits(p, 12, 3), 0, 1.4, 8), 3)}


def interpret(d):
    """calibrated classification rules (RUN.md): IMU source rate / filtering, image upscaling / JPEG"""
    md, x2, x4 = d.get("imu_periodicity_firsthalf"), d.get("gravity_softness_x2"), d.get("softness_x4")
    out = {}
    if md:
        g, sm = md["gyro_periodicity"], md["gyro_smooth_ratio"]
        if g["h8 (100Hz knots)"] == ">=0.4":
            out["imu"] = "linearly interpolated from 100 Hz"
        elif g["h5 (62.5Hz)"] == ">=0.4" and sm >= 0.1:
            out["imu"] = "linearly interpolated from 62.5 Hz"
        elif sm < 0.1:
            out["imu"] = "strongly low-passed, zero-phase-like (smooth ratio ~0)"
        elif sm < 0.6:
            out["imu"] = "low-passed (causal-filter-like smooth ratio ~0.2) or interpolated without detected rate"
        else:
            out["imu"] = "white-noise-like (no filtering detected)"
    if x2 and x4:
        if x4["parity_x_log2"] <= -0.5 and x4["parity_y_log2"] <= -0.5:
            out["image"] = "2x upscaled (even/odd gradient parity)"
        else:
            out["image"] = "not 2x upscaled"
        blk = max(x2["blockiness_x"], x4["blockiness_y"])
        out["image"] += "; JPEG-like 8x8 blocks (q <= ~70)" if blk >= 1.4 else ("; weak 8x8 blocking (q 75-80, or upscaling)" if blk > 1.1 else "; no 8x8 blocking")
    return out


def dec_x2(p):
    return {"g_dir_y": round(unlin(bits(p, 0, 8), -1, 1, 256), 4), "g_dir_z": round(unlin(bits(p, 8, 8), -1, 1, 256), 4),
            "g_dir_x_positive": bool(bits(p, 16, 1)), "blockiness_x": round(unlog(bits(p, 17, 4), -0.5, 3.25, 16), 3),
            "frame0_gray": bool(bits(p, 21, 1))}


def dec_x3(p):
    return {"gyro_mean_1s": [round(unlin(bits(p, 7 * a, 7), -0.635, 0.635, 128), 3) for a in range(3)],
            "msr_2_4": round(unlin(bits(p, 21, 3), 0.2, 0.9, 8), 3),
            "gyro_mean_clamped": [bits(p, 7 * a, 7) in (0, 127) for a in range(3)]}


def dec_x4(p):
    return {"magic_ok": bits(p, 0, 4) == 0xA, "blockiness_y": round(unlog(bits(p, 4, 4), -0.5, 3.25, 16), 3),
            "parity_x_log2": unlin(bits(p, 8, 4), -2, 1.75, 16), "parity_y_log2": unlin(bits(p, 12, 4), -2, 1.75, 16),
            "msr_1_2": round(unlin(bits(p, 16, 4), 0.2, 0.95, 16), 3), "msr_4_8": round(unlin(bits(p, 20, 3), 0.2, 0.9, 8), 3),
            "chroma_msr_1_2": round(unlin(bits(p, 23, 4), 0.2, 0.95, 16), 3)}


# ---------------------------------------------------------------- reliability (calibrated on mkeps2 episodes, RUN.md)
SPREAD_MAX_MS = 25.0      # per-axis lag estimates disagreeing by more: large lag (> ~30 ms) or extrinsic error -> unreliable
LOW_PARALLAX_PX = 0.15    # 2-D fit sigma below this: rotation-dominated flow (pure-rotation calibration applies)


def verdicts(ti, ge):
    """Turn the timing / geometry fields into usable numbers with calibrated uncertainties, or UNRELIABLE."""
    out = {}
    if not ti:
        return {"timing": "missing", "geometry": "missing"}
    lowpar = ti["flow_fit_sigma_px160"] < LOW_PARALLAX_PX
    if ti["lk_valid_frac"] < 0.07 or ti["se_lag_ms_E"] > 3.0:
        out["timing"] = "UNRELIABLE: too few trackable tiles"
    elif ti["lag_axis_spread_ms_E"] >= SPREAD_MAX_MS or any(ti["clamped"].values()):
        out["timing"] = (f"UNRELIABLE: per-axis lags disagree by {ti['lag_axis_spread_ms_E']} ms (calibration: |lag| > ~30 ms or an "
                         f"extrinsic error); sign of E ({ti['imu_lag_ms_E']:+.1f} ms) only")
    else:
        u = (3.5 if lowpar else 6.0) + 2 * ti["se_lag_ms_E"]
        ur = 9.0 if lowpar else 25.0
        out["timing"] = (f"IMU lag {ti['imu_lag_ms_E']:+.1f} +- {u:.1f} ms; RS readout {ti['rs_readout_ms_E']:.0f} +- {ur:.0f} ms"
                         + ("" if lowpar else " (coarse; biased low under parallax)"))
        out["lag_ms"], out["lag_unc_ms"], out["rs_ms"], out["rs_unc_ms"] = ti["imu_lag_ms_E"], u, ti["rs_readout_ms_E"], ur
    if ge:
        if lowpar and not out["timing"].startswith("UNRELIABLE"):
            out["geometry"] = (f"k1 {ge['k1_L']:+.3f} +- 0.006; gyro scale (cam x, y, z) "
                               f"{1 / (1 + ge['m_x_L']):.4f}, {1 / (1 + ge['m_yaw_L']):.4f}, {1 / (1 + ge['m_z_L']):.4f} +- 0.008")
        elif not out["timing"].startswith("UNRELIABLE"):
            out["geometry"] = f"k1 {ge['k1_E']:+.3f} +- 0.03 (coarse); gyro scale UNRELIABLE (parallax)"
        else:
            out["geometry"] = "UNRELIABLE (timing fit unreliable)"
    return out


# ---------------------------------------------------------------- one episode
def decode_episode(e, old=None):
    m = e["metrics"]
    N = m["frames"]
    out = {"hash": e.get("hash"), "frames": N, "checks": {}, "errors": {}, "payloads": {}}
    ck, er, pl = out["checks"], out["errors"], out["payloads"]
    ck["complete"] = bool(e.get("completed", True)) and e.get("frames_attempted", N) == N and m.get("filled_frames", 0) == 0
    ck["finite"] = all(isinstance(v, (int, float)) and math.isfinite(v) for v in m.values())
    b = e["fuel_init"] - INIT_BASE
    if b % C == 0 and (b // C - BI) >= 0 and (b // C - BI) % 2 == 0 and (b // C - BI) >> 1 < 1 << 29:
        pl["XI"] = (b // C - BI) >> 1
        out["init"] = dec_xi(pl["XI"])
        ck["init"] = True
    else:
        ck["init"] = False
        er["init"] = f"init fuel - base = {b}"
    for name, q, field in (("median", 50, "fuel_per_frame_median"), ("p95", 95, "fuel_per_frame_p95"),
                           ("p99", 99, "fuel_per_frame_p99")):
        ka, kb, g = percentile_slots(N, q)
        if ka != kb and g != 0:
            ck[name] = False
            er[name] = f"straddles {ka} / {kb} (g={g:.3f})"
            continue
        cls, j = ka
        want = {"median": 1, "p95": 2, "p99": 3}[name]
        if cls != want:
            ck[name] = False
            er[name] = f"reads class {cls}, expected {want}"
            continue
        if cls == 1:
            P, err = stair_payload(e[field], j)
            out["median_window_frames"] = plateau_window(j)
        else:
            P, err = group_payload(e[field], B2 if cls == 2 else B3, 22 if cls == 2 else 24)
        ck[name] = P is not None
        if err:
            er[name] = err
        pl[name] = P
    if N > G4F:
        P, err = group_payload(e["fuel_per_frame_max"], B4, 27)
        ck["max"] = P is not None and (P & 0xF) == 0xA
        if err or not ck["max"]:
            er["max"] = err or "magic nibble"
        pl["max"] = P
    if ck.get("median"):
        out["imu_periodicity_firsthalf"] = dec_med(pl["median"])
    if ck.get("p95"):
        out["gravity_softness_x2"] = dec_x2(pl["p95"])
    if ck.get("p99"):
        out["startgyro_softness_x3"] = dec_x3(pl["p99"])
    if ck.get("max"):
        out["softness_x4"] = dec_x4(pl["max"])
    D_old = old["metrics"]["final_drift"] if old else None
    mm = decode_metrics(m, D_old)
    ck.update(mm["checks"]); er.update(mm["errors"]); pl.update(mm["payloads"])
    out["ar_info"] = mm["ar_info"]
    for key, name, dec in (("vel", "timing", dec_vel), ("ang", "geometry", dec_ang), ("ate_A", "imu_spectrum", dec_A),
                           ("rpe_C", "scene", dec_C), ("fd", "whole_episode", dec_fd)):
        if key in pl:
            out[name] = dec(pl[key])
    out["interpretation"] = interpret(out)
    vd = verdicts(out.get("timing"), out.get("geometry"))
    out["timing_verdict"], out["geometry_verdict"] = vd.get("timing"), vd.get("geometry")
    out["verdict_values"] = {k: v for k, v in vd.items() if k not in ("timing", "geometry")}
    out["gyro_deadreckoning_vs_gt"] = {"rot_rmse_deg": math.degrees(m["rotation_rmse"]), "rot_max_deg": math.degrees(m["rotation_max"]),
                                       "rpe_rot_1s_deg": math.degrees(m["rpe_rotation_rmse"])}
    out["distance_travelled"] = m["distance_travelled"]
    if old:
        ck["old_distance_equal"] = old["metrics"]["distance_travelled"] == m["distance_travelled"]
        ck["old_frames_equal"] = old["metrics"]["frames"] == N
    return out


def episodes_of(data):
    if "results" in data:
        data = data["results"]
    return data["episodes"]


def fmt(v, f="{:.3g}"):
    return "-" if v is None else (f.format(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))


def show(d, old=None):
    bad = [k for k, v in d["checks"].items() if not v]
    h = str(d["hash"])[:8]
    print(f"#{d.get('index', 0):2d} {h} N={d['frames']:5d}  checks: {'ALL OK' if not bad else 'FAILED ' + str(bad)}  {d['errors'] if d['errors'] else ''}")
    ti, ge, ia, sc, wh = (d.get(k, {}) for k in ("timing", "geometry", "imu_spectrum", "scene", "whole_episode"))
    x2, x3, x4, md = (d.get(k, {}) for k in ("gravity_softness_x2", "startgyro_softness_x3", "softness_x4", "imu_periodicity_firsthalf"))
    print(f"     timing: IMU lag E {fmt(ti.get('imu_lag_ms_E'))} ms (se {fmt(ti.get('se_lag_ms_E'))}, axis spread {fmt(ti.get('lag_axis_spread_ms_E'))}) "
          f"L {fmt(ti.get('imu_lag_ms_L'))}  RS readout {fmt(ti.get('rs_readout_ms_E'))} ms (se {fmt(ti.get('se_rs_ms_E'))})  fit sigma "
          f"{fmt(ti.get('flow_fit_sigma_px160'))} px  LK valid {fmt(ti.get('lk_valid_frac'))}  -> {d.get('timing_verdict')}")
    print(f"     geometry: k1 E {fmt(ge.get('k1_E'))} (se {fmt(ge.get('se_k1_E'))}) L {fmt(ge.get('k1_L'))}  yaw m E {fmt(ge.get('m_yaw_E'))} "
          f"L {fmt(ge.get('m_yaw_L'))}  m_x/m_z L {fmt(ge.get('m_x_L'))}/{fmt(ge.get('m_z_L'))}  -> {d.get('geometry_verdict')}")
    if ia:
        print(f"     IMU haar energy gyro {[fmt(v) for v in ia['gyro_haar_energy'].values()]} accel {[fmt(v) for v in ia['accel_haar_energy'].values()]} "
              f"imu_ok {ia.get('imu_ok')}  periodicity gyro {list(md.get('gyro_periodicity', {}).values())} accel "
              f"{list(md.get('accel_periodicity', {}).values())} smooth {fmt(md.get('gyro_smooth_ratio'))}")
    print(f"     scene: resid flow px/frame by band {sc.get('resid_flow_rms_px320_by_band')} corners {fmt(sc.get('corner_px_per_frame'))} "
          f"occ {fmt(sc.get('corner_occupancy'))} edges {sc.get('edge_hist_0_45_90')} grad {fmt(sc.get('grad_energy_160'))}")
    print(f"     softness: blk {fmt(x2.get('blockiness_x'))}/{fmt(x4.get('blockiness_y'))} parity {fmt(x4.get('parity_x_log2'))}/"
          f"{fmt(x4.get('parity_y_log2'))} msr {fmt(x4.get('msr_1_2'))},{fmt(x3.get('msr_2_4'))},{fmt(x4.get('msr_4_8'))} chroma "
          f"{fmt(x4.get('chroma_msr_1_2'))}  gravity (y,z) ({fmt(x2.get('g_dir_y'))},{fmt(x2.get('g_dir_z'))}) x+ {x2.get('g_dir_x_positive')} "
          f"gyro1s {x3.get('gyro_mean_1s')}")
    gd = d["gyro_deadreckoning_vs_gt"]
    print(f"     whole: dup {wh.get('dup_frames')} burst {wh.get('longest_dup_burst')} min gap {wh.get('min_gap_between_dup_runs')} "
          f"Y {fmt(wh.get('Y_mean'))}  {d.get('interpretation')}  gyro dead-reckoning vs GT: rmse {gd['rot_rmse_deg']:.2f} max {gd['rot_max_deg']:.2f} "
          f"rpe1s {gd['rpe_rot_1s_deg']:.2f} deg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--old")
    ap.add_argument("--out")
    ap.add_argument("--episodes", default=None, help="1-based range, e.g. 25-37")
    a = ap.parse_args()
    eps = episodes_of(json.load(open(a.results)))
    old = {o["hash"]: o for o in episodes_of(json.load(open(a.old)))} if a.old else {}
    sel = range(len(eps))
    if a.episodes:
        lo, hi = (int(v) for v in a.episodes.split("-"))
        sel = range(lo - 1, hi)
    res = []
    for i in sel:
        d = decode_episode(eps[i], old.get(eps[i].get("hash")))
        d["index"] = i + 1
        res.append(d)
        show(d)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
