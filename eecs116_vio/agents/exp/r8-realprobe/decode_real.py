"""Decode the r8 real-world probe (r8.c) from a results JSON.

    python decode_real.py RESULTS.json [--old OLDPROBE.json] [--out OUT.json] [--episodes 25-37]

RESULTS.json: the server /submissions/<id> JSON (results.episodes) or a local viobench report.json (episodes).
--old: the old probe's results on the same episodes (eecs116_vio/real/oldprobe_rescored_6b316c1f.json); adds exact
cross-checks (distance_travelled) and the final-position decode (|p_last| = old final_drift).
Plain Python 3 (no numpy needed). Every channel has checks; a failed check is printed, never silently decoded.
"""
import argparse
import json
import math
from decimal import Decimal, getcontext

getcontext().prec = 60

# ---------------------------------------------------------------- calibrated constants (calib.py, RUN.md)
W_BASE = 10503792       # fuel of every frame k >= 1 before burning (frame 0 is larger: strtod config parse)
C = 11                  # fuel per burn iteration
INIT_BASE = 602735       # init fuel before burning (fixed-cost parser + bump alloc); identical on all 8 validation configs
# ---------------------------------------------------------------- layout (must match r8.c)
G2A, G3A, G4F, LATCH_E = 409, 505, 530, 408
W_ST, OFF_ST, J_MAX, S_ST = 100, 46, 30, 1 << 17
B2, B3, B4, BI = 1 << 22, 1 << 25, 1 << 27, 1 << 20
PI = math.pi


def unlin(q, lo, hi, levels):
    return lo + q / (levels - 1) * (hi - lo)


def unlog(q, lo2, hi2, levels):
    return 2.0 ** unlin(q, lo2, hi2, levels)


def bits(x, s, n):
    return (x >> s) & ((1 << n) - 1)


def chk15(p):
    return sum((p >> (4 * i)) & 15 for i in range(11)) % 15


# ---------------------------------------------------------------- fuel layout
def frame_key(k):
    """(class, plateau) of frame k: class 1 staircase, 2/3/4 the fixed groups."""
    if G2A <= k < G3A:
        return (2, 0)
    if G3A <= k < G4F:
        return (3, 0)
    if k == G4F:
        return (4, 0)
    return (1, min((k + OFF_ST) // W_ST, J_MAX))


def percentile_slots(N, q):
    """numpy 'linear' percentile: the two sorted ranks it reads, their keys, and the weight of the upper one."""
    keys = sorted(frame_key(k) for k in range(N))
    r = (q / 100.0) * (N - 1)
    lo = int(math.floor(r))
    hi = min(lo + 1, N - 1)
    g = r - lo
    return keys[lo], keys[hi], g


def plateau_window(j):
    """frames whose statistics the payload of staircase plateau j carries: 0..last"""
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
def metric_payload(S, U, C_max):
    """S = N * rmse^2 (or final_drift^2) = V^2 - 2 V u + c with |u| <= U, 0 <= c <= C_max, V = 64 (2^20 + Q).
    Returns (Q, payload, u_estimate, error)."""
    S = Decimal(S)
    U = Decimal(repr(float(U)))
    C_max = Decimal(repr(float(C_max)))
    root = S.sqrt()
    cands = []
    qlo = int((root - U - 16) / 64) - (1 << 20) - 1
    qhi = int((root + U + 16) / 64) - (1 << 20) + 1
    for Q in range(max(qlo, 0), qhi + 1):
        V = Decimal(64 * ((1 << 20) + Q))
        u = (V * V - S) / (2 * V)          # ignores c (c / 2V < 1e-6 at these V)
        if abs(u) <= U + C_max / (2 * V) + 8:
            cands.append((Q, float(u)))
    ok = [(Q, u) for Q, u in cands if Q < 15 << 42 and (Q >> 42) == chk15(Q & ((1 << 42) - 1))]
    if len(ok) != 1:
        return None, None, None, f"{len(cands)} candidates, {len(ok)} with a valid check nibble"
    Q, u = ok[0]
    return Q, Q & ((1 << 42) - 1), u, None


# ---------------------------------------------------------------- field decoders
def dec_xi(XI):
    return {"fx": bits(XI, 0, 14) * 0.025, "fy": bits(XI, 14, 14) * 0.025, "cfg_ok": bool(bits(XI, 28, 1))}


def dec_vel(p):
    t = lambda q: round(-0.32 + q * 0.01, 3)
    return {"cx": bits(p, 0, 14) * 0.02, "cy": bits(p, 14, 14) * 0.02, "tx": t(bits(p, 28, 6)), "ty": t(bits(p, 34, 6)),
            "parsers_agree": bool(bits(p, 40, 1)), "frame0_gray": bool(bits(p, 41, 1)),
            "t_clamped": [bits(p, s, 6) in (0, 63) for s in (28, 34)]}


def rotvec_to_R(rv):
    th = math.sqrt(sum(v * v for v in rv))
    if th < 1e-12:
        return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    kx, ky, kz = (v / th for v in rv)
    c, s, C1 = math.cos(th), math.sin(th), 1 - math.cos(th)
    return [[c + kx * kx * C1, kx * ky * C1 - kz * s, kx * kz * C1 + ky * s],
            [ky * kx * C1 + kz * s, c + ky * ky * C1, ky * kz * C1 - kx * s],
            [kz * kx * C1 - ky * s, kz * ky * C1 + kx * s, c + kz * kz * C1]]


def dec_ang(p):
    rv = [unlin(bits(p, 12 * i, 12), -PI, PI, 4096) for i in range(3)]
    R = rotvec_to_R(rv)
    return {"rotvec": [round(v, 5) for v in rv], "R_cam_imu": [[round(v, 4) for v in row] for row in R],
            "tz": round(-0.32 + bits(p, 36, 6) * 0.01, 3), "tz_clamped": bits(p, 36, 6) in (0, 63)}


def binv(q):
    return None if q == 0 else round(unlin(q - 1, 0.2, 1.0, 31), 4)


def dec_fd(p):
    dq = bits(p, 39, 3)
    return {"Y_mean": unlin(bits(p, 0, 6), 0, 255, 64), "grad_energy": unlog(bits(p, 6, 5), -2, 13.5, 32),
            "blur_x_lt60": binv(bits(p, 11, 5)), "blur_x_60_200": binv(bits(p, 16, 5)),
            "w_cam_y_rms": unlog(bits(p, 21, 4), -6, 1.5, 16), "w_cam_xz_rms": unlog(bits(p, 25, 4), -6, 1.5, 16),
            "jerk_rms": unlog(bits(p, 29, 4), -1, 6.5, 16), "gyro_max_abs": unlog(bits(p, 33, 3), -2, 5, 8),
            "accel_max_abs": unlog(bits(p, 36, 3), 0, 7, 8),
            "dup_frames": 0 if dq == 0 else f"~{2 ** (dq - 1)}" + ("+" if dq == 7 else "")}


LEV = ["<1e-4", "1e-4..1e-2", "1e-2..0.1", ">=0.1"]


def dec_med(p):
    return {"noise_floor_std": unlog(bits(p, 0, 4), -3, 4.5, 16), "vignetting_corner_over_centre": unlin(bits(p, 4, 4), 0.4, 1.6, 16),
            "saturated_frac": LEV[bits(p, 8, 2)], "black_frac": LEV[bits(p, 10, 2)],
            "dY_frame_rms": unlog(bits(p, 12, 3), -4, 3, 8)}


def dec_x2(p):
    return {"accel_norm_1s": unlin(bits(p, 0, 6), 9.3, 10.3, 64), "g_dir_x": unlin(bits(p, 6, 5), -1, 1, 32),
            "g_dir_y": unlin(bits(p, 11, 5), -1, 1, 32), "g_dir_z_positive": bool(bits(p, 16, 1)),
            "imu_dt_jitter_rms": unlog(bits(p, 17, 3), -24, -3, 8), "imu_smooth_ratio": unlin(bits(p, 20, 2), 0, 1.5, 4)}


def dec_x3(p):
    return {"gyro_mean_1s": [round(unlin(bits(p, 6 * a, 6), -0.0465, 0.0465, 64), 4) for a in range(3)],
            "gyro_std_1s": unlog(bits(p, 18, 3), -9, 1.5, 8), "accel_norm_std_1s": unlog(bits(p, 21, 3), -8, 2.5, 8)}


def dec_x4(p):
    return {"magic_ok": bits(p, 0, 4) == 0xA, "gyro_sigma": unlog(bits(p, 4, 6), -12, 0, 64),
            "accel_sigma": unlog(bits(p, 10, 6), -10, 2, 64), "gyro_lsb": unlog(bits(p, 16, 4), -18, -3, 16),
            "accel_lsb": unlog(bits(p, 20, 4), -16, -1, 16), "imu_ok": bool(bits(p, 24, 1)),
            "colour_frac": ["0 (gray)", "<1e-3", "1e-3..0.1", ">=0.1"][bits(p, 25, 2)]}


# ---------------------------------------------------------------- one episode
def decode_episode(e, old=None):
    m = e["metrics"]
    N = m["frames"]
    out = {"hash": e.get("hash"), "frames": N, "checks": {}, "errors": {}, "payloads": {}}
    ck, er, pl = out["checks"], out["errors"], out["payloads"]
    ck["complete"] = bool(e.get("completed", True)) and e.get("frames_attempted", N) == N and m.get("filled_frames", 0) == 0

    # init
    b = e["fuel_init"] - INIT_BASE
    if b % C == 0 and (b // C - BI) >= 0 and (b // C - BI) % 2 == 0 and (b // C - BI) >> 1 < 1 << 29:
        pl["XI"] = (b // C - BI) >> 1
        out["init"] = dec_xi(pl["XI"])
        ck["init"] = True
    else:
        ck["init"] = False
        er["init"] = f"init fuel - base = {b}"

    # fuel order statistics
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
        out["median_half"] = dec_med(pl["median"])
    if ck.get("p95"):
        out["early_x2"] = dec_x2(pl["p95"])
    if ck.get("p99"):
        out["early_x3"] = dec_x3(pl["p99"])
    if ck.get("max"):
        out["early_x4"] = dec_x4(pl["max"])

    # metric channels
    D = old["metrics"]["final_drift"] if old else 40.0
    for name, S, U, Cm, dec in (
            ("vel", Decimal(N) * Decimal(m["velocity_rmse"]) ** 2, 28, 100 * N, dec_vel),
            ("ang", Decimal(N) * Decimal(m["angular_velocity_rmse"]) ** 2, 28, 400 * N, dec_ang),
            ("fd", Decimal(m["final_drift"]) ** 2, min(D, 28), D * D, dec_fd)):
        Q, P, u, err = metric_payload(S, U, Cm)
        ck[name] = P is not None
        if err:
            er[name] = err
            continue
        pl[name] = P
        out[{"vel": "camera_vel", "ang": "camera_ang", "fd": "whole_episode"}[name]] = dec(P)
        out[name + "_residual"] = u
    if ck.get("fd") and old:
        out["gt_last_x_cam0"] = out["fd_residual"]   # p_last,x in camera-0 axes (|p_last| = old final_drift)

    # ground-truth attitude statistics (orientation output = identity)
    out["gt_attitude"] = {"rot_rmse_deg": math.degrees(m["rotation_rmse"]), "rot_max_deg": math.degrees(m["rotation_max"]),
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
    for d in res:
        bad = [k for k, v in d["checks"].items() if not v]
        h = str(d["hash"])[:8]
        print(f"#{d['index']:2d} {h} N={d['frames']:5d}  checks: {'ALL OK' if not bad else 'FAILED ' + str(bad)}  {d['errors'] if d['errors'] else ''}")
        ini, cv, ca = d.get("init", {}), d.get("camera_vel", {}), d.get("camera_ang", {})
        print(f"     cam fx {fmt(ini.get('fx'), '{:.3f}')} fy {fmt(ini.get('fy'), '{:.3f}')} cx {fmt(cv.get('cx'), '{:.2f}')} "
              f"cy {fmt(cv.get('cy'), '{:.2f}')} cfg_ok {ini.get('cfg_ok')} agree {cv.get('parsers_agree')}  "
              f"t ({fmt(cv.get('tx'))}, {fmt(cv.get('ty'))}, {fmt(ca.get('tz'))}) rotvec {ca.get('rotvec')}")
        w, x2, x3, x4, md = d.get("whole_episode", {}), d.get("early_x2", {}), d.get("early_x3", {}), d.get("early_x4", {}), d.get("median_half", {})
        print(f"     whole: Y {fmt(w.get('Y_mean'), '{:.0f}')} grad {fmt(w.get('grad_energy'), '{:.0f}')} blur {fmt(w.get('blur_x_lt60'))}/"
              f"{fmt(w.get('blur_x_60_200'))} wy {fmt(w.get('w_cam_y_rms'))} wxz {fmt(w.get('w_cam_xz_rms'))} jerk {fmt(w.get('jerk_rms'))} "
              f"|w|max {fmt(w.get('gyro_max_abs'))} |a|max {fmt(w.get('accel_max_abs'))} dup {w.get('dup_frames')}")
        print(f"     early: sig_g {fmt(x4.get('gyro_sigma'))} sig_a {fmt(x4.get('accel_sigma'))} lsb {fmt(x4.get('gyro_lsb'))}/{fmt(x4.get('accel_lsb'))} "
              f"imu_ok {x4.get('imu_ok')} colour {x4.get('colour_frac')} | |a|1s {fmt(x2.get('accel_norm_1s'), '{:.3f}')} gdir "
              f"({fmt(x2.get('g_dir_x'), '{:.2f}')},{fmt(x2.get('g_dir_y'), '{:.2f}')},z+{x2.get('g_dir_z_positive')}) jit {fmt(x2.get('imu_dt_jitter_rms'))} "
              f"smooth {fmt(x2.get('imu_smooth_ratio'))} | g1s {x3.get('gyro_mean_1s')} gstd {fmt(x3.get('gyro_std_1s'))} astd {fmt(x3.get('accel_norm_std_1s'))}")
        print(f"     half: noise {fmt(md.get('noise_floor_std'))} vign {fmt(md.get('vignetting_corner_over_centre'))} sat {md.get('saturated_frac')} "
              f"blk {md.get('black_frac')} dY {fmt(md.get('dY_frame_rms'))} (frames {d.get('median_window_frames')})  "
              f"GT rot rmse/max {d['gt_attitude']['rot_rmse_deg']:.1f}/{d['gt_attitude']['rot_max_deg']:.1f} deg, rpe_rot "
              f"{d['gt_attitude']['rpe_rot_1s_deg']:.1f} deg/s")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
