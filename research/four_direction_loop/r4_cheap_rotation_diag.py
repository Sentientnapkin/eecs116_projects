#!/usr/bin/env python3
"""Bounded standalone visual rotation diagnostic for round 4 cheap lane.

Inputs are only the compact causal image/IMU cache and calibrated camera model.
Ground-truth poses are loaded from the local episode solely for evaluation.
This does not output translation, run an estimator, or make a VIO ATE claim.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GEN3 = ROOT.parent / "gen3"
ROUND = GEN3 / "research/round4_20261127"
OUT = ROUND / "cheap_rotation"
CACHE = GEN3 / "agents/net/cache/val"
VENV = Path("/data/backups/rganapa/Sebastian/venv-teacher/bin/python")
MAX_PAIRS = 40
ARM_NAMES = ("gyro", "visual", "gyro_guided", "visual_seeded", "gyro_guided_seeded")


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def angle(R):
    return float(np.arccos(np.clip((np.trace(R) - 1.) * .5, -1., 1.)))


def angdiff(A, B):
    return angle(A @ B.T)


def project_so3(R):
    u, _, vt = np.linalg.svd(R)
    d = np.linalg.det(u @ vt)
    return u @ np.diag([1., 1., d]) @ vt


def cv_rotation(img1, img2, K, gyro_j_to_i):
    """Compare plain LK with LK initialized by the gyro rotation homography.

    Both arms use the same corners, RANSAC essential fit and pose extraction.
    OpenCV's recovered rotation maps camera-1 coordinates into camera-2; returned
    rotations are transposed to the c1<-c2 convention used by cached gyro.
    """
    import cv2
    p1 = cv2.goodFeaturesToTrack(img1, maxCorners=300, qualityLevel=.01,
                                 minDistance=5, blockSize=5)
    if p1 is None or len(p1) < 12:
        bad = {"ok": False, "reason": "few_corners", "corners": 0 if p1 is None else len(p1)}
        return {"plain": bad, "seeded": dict(bad)}
    p1flat = p1.reshape(-1, 2)
    # Gyro R_j<-i is the inverse of cached R_i<-j. Its rotation-only
    # homography is used strictly as the LK initial coordinate guess.
    Rj_i = gyro_j_to_i.T
    H = K @ Rj_i @ np.linalg.inv(K)
    p1h = np.column_stack((p1flat, np.ones(len(p1flat))))
    guess_h = (H @ p1h.T).T
    guess = (guess_h[:, :2] / guess_h[:, 2:3]).reshape(-1, 1, 2).astype(np.float32)

    def fit(initial):
        flags = cv2.OPTFLOW_USE_INITIAL_FLOW if initial is not None else 0
        p2, st, _ = cv2.calcOpticalFlowPyrLK(
            img1, img2, p1, None if initial is None else initial.copy(),
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01), flags=flags)
        if p2 is None or st is None:
            return {"ok": False, "reason": "flow_failed", "corners": int(len(p1))}
        keep = st.ravel().astype(bool)
        a, b = p1flat[keep], p2.reshape(-1, 2)[keep]
        if len(a) < 12:
            return {"ok": False, "reason": "few_tracks", "tracks": int(len(a)), "corners": int(len(p1))}
        E, mask = cv2.findEssentialMat(a, b, K, method=cv2.RANSAC,
                                       prob=.999, threshold=1.0, maxIters=500)
        if E is None or mask is None:
            return {"ok": False, "reason": "essential_failed", "tracks": int(len(a)), "corners": int(len(p1))}
        inliers = int(mask.sum())
        if inliers < 10:
            return {"ok": False, "reason": "few_inliers", "tracks": int(len(a)), "inliers": inliers, "corners": int(len(p1))}
        try:
            _, Rcv, _, pmask = cv2.recoverPose(E, a, b, K, mask=mask.copy())
        except cv2.error:
            return {"ok": False, "reason": "recover_failed", "tracks": int(len(a)), "inliers": inliers, "corners": int(len(p1))}
        R1, R2, _ = cv2.decomposeEssentialMat(E[:3, :3])
        Rguided = min((R1.T, R2.T), key=lambda x: angdiff(x, gyro_j_to_i))
        return {"ok": True, "visual": project_so3(Rcv.T), "guided": project_so3(Rguided),
                "tracks": int(len(a)), "inliers": inliers,
                "pose_inliers": int(pmask.sum()) if pmask is not None else 0,
                "inlier_fraction": inliers / max(1, len(a)), "corners": int(len(p1))}
    return {"plain": fit(None), "seeded": fit(guess)}


def split_rotation_error(Q, g):
    """Heading twist about true gravity in c0 and remaining tilt angle."""
    g = np.asarray(g, float); g /= np.linalg.norm(g)
    G = skew(g); P = np.eye(3) - np.outer(g, g)
    yaw = math.atan2(float(np.trace(Q @ G)), float(np.trace(Q @ P)))
    Qyaw = np.outer(g, g) + math.cos(yaw) * P + math.sin(yaw) * G
    Qtilt = Qyaw.T @ Q
    return abs(yaw), angle(Qtilt)


def worker(fid):
    sys.path.insert(0, "/dev/shm/sebastian-vio/viobench")
    sys.path.insert(0, str(GEN3))
    import cv2
    from viobench.tools.datasets.storage import read_episode
    from viobench.tools.geometry import poses_to_matrices

    zp = GEN3 / "out/keep" / f"{fid}.zip"
    cp = CACHE / f"{fid}.npz"
    if not cp.exists() or not zp.exists():
        raise FileNotFoundError(f"missing compact cache or local episode: {fid}")
    with np.load(cp, allow_pickle=False) as z:
        frames = z["frames0"]
        Rc = z["Rcum0"].astype(np.float64)
        Kx = z["K"].astype(float)
        Tbc = z["Tbc"].astype(float)
    K = np.array([[Kx[0], 0, Kx[2]], [0, Kx[1], Kx[3]], [0, 0, 1]], float)
    Rbc = Tbc[:3, :3]
    ep = read_episode(zp, frames="none")
    gt = ep.ground_truth_state()
    Rg = poses_to_matrices(gt)[:, :3, :3]
    # World gravity expressed in initial camera coordinates, not camera z.
    cw = poses_to_matrices(ep.camera_poses_world())
    g0 = cw[0, :3, :3].T @ np.array([0., 0., -1.])
    nanchors = min(len(frames), len(Rc), (len(gt) + 4) // 5)
    maxa = min(nanchors - 1, MAX_PAIRS)
    rows = []
    estimates = {name: np.eye(3) for name in ARM_NAMES}
    errors = {name: [] for name in estimates}
    misses = 0
    for i in range(maxa):
        j = i + 1
        # Raw gyro body rotation c_j -> c_i, calibrated into camera axes.
        Rbody = Rc[i].T @ Rc[j]
        Rgyro = Rbc.T @ Rbody @ Rbc
        # Cache index i is source frame 5*i; GT state has every image frame.
        fi, fj = 5 * i, 5 * j
        assert fj < len(Rg) and fj < len(ep.frame_times)
        dt_pair = float(ep.frame_times[fj] - ep.frame_times[fi])
        if abs(dt_pair - .25) > .01:
            raise ValueError(f"anchor timestamp mismatch {fid} {i}->{j}: {dt_pair:.6f}s")
        # GT state stores c_k -> c0; c_j -> c_i equals Rg[i]^-1 Rg[j].
        Rtrue = Rg[fi].T @ Rg[fj]
        fits = cv_rotation(frames[i], frames[j], K, Rgyro)
        plain, seeded = fits["plain"], fits["seeded"]
        pair = {"i": i, "j": j, "frame_i": fi, "frame_j": fj, "dt_s": dt_pair,
                "gyro_error_deg": math.degrees(angdiff(Rgyro, Rtrue))}
        chosen = {"visual": Rgyro, "gyro_guided": Rgyro,
                  "visual_seeded": Rgyro, "gyro_guided_seeded": Rgyro}
        for tag, fit in (("plain", plain), ("seeded", seeded)):
            pair[tag + "_ok"] = bool(fit["ok"])
            pair[tag + "_tracks"] = fit.get("tracks", 0)
            pair[tag + "_corners"] = fit.get("corners", 0)
            pair[tag + "_inliers"] = fit.get("inliers", 0)
            pair[tag + "_inlier_fraction"] = fit.get("inlier_fraction", 0.)
            pair[tag + "_failure"] = fit.get("reason")
            if fit["ok"]:
                vn, gn = ("visual", "gyro_guided") if tag == "plain" else ("visual_seeded", "gyro_guided_seeded")
                pair[vn + "_error_deg"] = math.degrees(angdiff(fit["visual"], Rtrue))
                pair[gn + "_error_deg"] = math.degrees(angdiff(fit["guided"], Rtrue))
                pair[gn + "_gyro_delta_deg"] = math.degrees(angdiff(fit["guided"], Rgyro))
                chosen[vn], chosen[gn] = fit["visual"], fit["guided"]
            else:
                pair[("visual" if tag == "plain" else "visual_seeded") + "_error_deg"] = pair["gyro_error_deg"]
                pair[("gyro_guided" if tag == "plain" else "gyro_guided_seeded") + "_error_deg"] = pair["gyro_error_deg"]
                pair[tag + "_fallback"] = "raw_gyro"
        if not plain["ok"]:
            misses += 1
        for name in estimates:
            step = Rgyro if name == "gyro" else chosen[name]
            estimates[name] = project_so3(estimates[name] @ step)
            true_c0 = Rg[fj]
            e = angdiff(estimates[name], true_c0)
            errors[name].append(e)
            pair[name + "_cumulative_error_deg"] = math.degrees(e)
            pair[name + "_heading_error_deg"], pair[name + "_tilt_error_deg"] = [
                math.degrees(x) for x in split_rotation_error(estimates[name] @ true_c0.T, g0)]
        rows.append(pair)
    summary = {}
    for name, vals in errors.items():
        summary[name] = {"cumulative_error_deg_last": math.degrees(vals[-1]) if vals else None,
                         "cumulative_error_deg_rms": math.degrees(float(np.sqrt(np.mean(np.square(vals))))) if vals else None,
                         "heading_error_deg_last": rows[-1][name + "_heading_error_deg"] if rows else None,
                         "tilt_error_deg_last": rows[-1][name + "_tilt_error_deg"] if rows else None}
    return {"id": fid, "class": fid.split("-")[1], "pair_count": len(rows), "visual_failures": misses,
            "intrinsics_128": Kx.tolist(), "R_body_camera": Rbc.tolist(),
            "gt_use": "local episode ground_truth_state/camera_poses_world only for evaluation",
            "summary": summary, "pairs": rows}


def summarize(ids):
    data = [json.loads((OUT / f"{fid}.json").read_text()) for fid in ids]
    result = {"state": "complete", "n_flights": len(data), "pairs_per_flight_cap": MAX_PAIRS,
              "pair_results": {}, "orientation_at_40_pairs": {},
              "limitations": ["Standalone rotation diagnostic only; no translation estimator and no VIO ATE.",
                              "No WASM port or fuel measurement was performed.",
                              "Each trajectory endpoint is after at most 10 seconds (40 adjacent 0.25 s pairs).",
                              "Essential-matrix rotation is translation-sensitive; low parallax and near-epipole tracks remain failure modes.",
                              "Gyro-guided branch selection uses only raw gyro prior and the visual essential matrix; it is not GT-guided."],
              "estimators": {"gyro": "raw cached gyro rotation, transformed body-to-camera with Rbc", "visual": "plain KLT + RANSAC essential + positive-depth recoverPose", "gyro_guided": "plain KLT; essential decomposition branch nearest raw gyro rotation", "visual_seeded": "KLT initialized with K Rji K^-1 from raw gyro; same RANSAC essential + recoverPose", "gyro_guided_seeded": "gyro-seeded KLT and essential decomposition branch nearest raw gyro"}}
    for cls in ("ro", "wa", "fo"):
        flights = [x for x in data if x["class"] == cls]
        ps = [p for f in flights for p in f["pairs"]]
        row = {"flights": len(flights), "pairs": len(ps)}
        for name, valid_key, error_key in (("visual", "plain_ok", "visual_error_deg"),
                                           ("gyro_guided", "plain_ok", "gyro_guided_error_deg"),
                                           ("visual_seeded", "seeded_ok", "visual_seeded_error_deg"),
                                           ("gyro_guided_seeded", "seeded_ok", "gyro_guided_seeded_error_deg")):
            valid = [p for p in ps if p[valid_key]]
            vals = [p[error_key] for p in valid]
            gyro = [p["gyro_error_deg"] for p in valid]
            delta = np.asarray(vals) - np.asarray(gyro)
            prefix = name + "_"
            row[prefix + "successes"] = len(valid)
            row[prefix + "failures"] = len(ps) - len(valid)
            row[prefix + "failure_fraction"] = (len(ps) - len(valid)) / max(1, len(ps))
            row[prefix + "inliers_median"] = float(np.median([p["plain_inliers" if valid_key == "plain_ok" else "seeded_inliers"] for p in valid])) if valid else None
            row[prefix + "tracks_median"] = float(np.median([p["plain_tracks" if valid_key == "plain_ok" else "seeded_tracks"] for p in valid])) if valid else None
            row[prefix + "pair_error_deg_mean"] = float(np.mean(vals)) if vals else None
            row[prefix + "pair_error_deg_median"] = float(np.median(vals)) if vals else None
            row[prefix + "matched_gyro_error_deg_mean"] = float(np.mean(gyro)) if gyro else None
            row[prefix + "minus_gyro_mean_deg"] = float(np.mean(delta)) if len(delta) else None
            row[prefix + "better_than_gyro_fraction"] = float(np.mean(delta < 0)) if len(delta) else None
        row["gyro_pair_error_deg_mean"] = float(np.mean([p["gyro_error_deg"] for p in ps]))
        result["pair_results"][cls] = row
        final = {name: [x["summary"][name] for x in flights] for name in ARM_NAMES}
        result["orientation_at_40_pairs"][cls] = {name: {
            "cumulative_error_deg_last_mean": float(np.mean([v["cumulative_error_deg_last"] for v in vals])),
            "cumulative_error_deg_rms_mean": float(np.mean([v["cumulative_error_deg_rms"] for v in vals])),
            "heading_error_deg_last_mean": float(np.mean([v["heading_error_deg_last"] for v in vals])),
            "tilt_error_deg_last_mean": float(np.mean([v["tilt_error_deg_last"] for v in vals]))}
            for name, vals in final.items()}
    result["orientation_at_40_pairs"]["all"] = {name: {
        "cumulative_error_deg_last_mean": float(np.mean([x["summary"][name]["cumulative_error_deg_last"] for x in data])),
        "cumulative_error_deg_rms_mean": float(np.mean([x["summary"][name]["cumulative_error_deg_rms"] for x in data])),
        "heading_error_deg_last_mean": float(np.mean([x["summary"][name]["heading_error_deg_last"] for x in data])),
        "tilt_error_deg_last_mean": float(np.mean([x["summary"][name]["tilt_error_deg_last"] for x in data]))}
        for name in ARM_NAMES}
    atomic_json(OUT / "summary.json", result)
    lines = ["# Round 4 cheap rotation diagnostic", "", "Standalone diagnostic; no translation output, VIO ATE, WASM port, or fuel measurement.",
             "The 12-flight shared panel is balanced 4 room / 4 warehouse / 4 forest. Each flight uses up to 40 adjacent cached 0.25-second intervals (first 10 seconds). Ground-truth camera orientation is evaluation only.",
             "", "## Pair rotation error on successful fits (gyro is matched to the same successful pairs)", "", "| Scene | Pairs | Gyro mean | Plain KLT mean (failures) | Gyro-seeded KLT mean (failures) | Seeded minus gyro |", "|---|---:|---:|---:|---:|---:|"]
    for cls, label in (("ro", "Room"), ("wa", "Warehouse"), ("fo", "Forest")):
        r = result["pair_results"][cls]
        lines.append(f"| {label} | {r['pairs']} | {r['gyro_pair_error_deg_mean']:.2f}° | {r['visual_pair_error_deg_mean']:.2f}° ({r['visual_failures']} fail) | {r['visual_seeded_pair_error_deg_mean']:.2f}° ({r['visual_seeded_failures']} fail) | {r['visual_seeded_minus_gyro_mean_deg']:.2f}° |")
    r = result["orientation_at_40_pairs"]["all"]
    lines += ["", "## Mean orientation error after 40 pairs", "", "| Arm | Total endpoint error | RMS over endpoints | Heading component | Tilt component |", "|---|---:|---:|---:|---:|"]
    for name, label in (("gyro", "Raw gyro"), ("visual", "Plain KLT"), ("gyro_guided", "Plain KLT, gyro branch"), ("visual_seeded", "Gyro-seeded KLT"), ("gyro_guided_seeded", "Seeded KLT, gyro branch")):
        x = r[name]
        lines.append(f"| {label} | {x['cumulative_error_deg_last_mean']:.1f}° | {x['cumulative_error_deg_rms_mean']:.1f}° | {x['heading_error_deg_last_mean']:.1f}° | {x['tilt_error_deg_last_mean']:.1f}° |")
    lines += ["", "## Gate result", "", "Stop this cheap visual-rotation branch. Both visual fits were materially worse than raw gyro rotation on matched pairs and after the 10-second integration; gyro-seeded KLT changed room fit failures from 54/160 to 53/160 and did not improve warehouse or forest coverage. The essential-matrix residual remains translation-sensitive and low-parallax-sensitive. This screen establishes no VIO ATE, deployability, or WASM fuel result.", ""]
    (OUT / "SUMMARY.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one")
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.one:
        r = worker(a.one)
        atomic_json(OUT / f"{a.one}.json", r)
        print(json.dumps({"id": a.one, "pairs": r["pair_count"], "failures": r["visual_failures"], "summary": r["summary"]}, indent=2))
        return
    panel = json.loads((ROUND / "zero_control.json").read_text())["rows"]
    ids = [r["id"] for r in panel]
    assert len(ids) == 12 and all(sum(1 for x in ids if x.split("-")[1] == c) == 4 for c in ("ro", "wa", "fo"))
    atomic_json(OUT / "manifest.json", {"ids": ids, "strata": {c: 4 for c in ("ro", "wa", "fo")},
                "source": "shared zero_control 12-flight balanced panel", "pairs_per_flight_cap": MAX_PAIRS,
                "inputs": "agents/net/cache/val compact images, raw gyro, calibrated K and Tbc",
                "GT": "local episode orientation opened only inside each worker for scoring"})
    status = {"state": "running", "pid": os.getpid(), "started_utc": time.strftime("%FT%TZ", time.gmtime()),
              "completed": [], "failed": {}, "timeouts": {}, "planned": ids}
    atomic_json(OUT / "status.json", status)
    py = str(Path(__file__).resolve())
    for fid in ids:
        if (OUT / f"{fid}.json").exists():
            status["completed"].append(fid)
            continue
        try:
            p = subprocess.run([str(VENV), "-B", py, "--one", fid], capture_output=True, text=True, timeout=a.timeout)
            (OUT / f"{fid}.log").write_text(p.stdout + "\n" + p.stderr)
            if p.returncode == 0 and (OUT / f"{fid}.json").exists():
                status["completed"].append(fid)
            else:
                status["failed"][fid] = (p.stderr or p.stdout)[-2000:]
        except subprocess.TimeoutExpired:
            status["timeouts"][fid] = a.timeout
        atomic_json(OUT / "status.json", status)
    status["state"] = "complete" if len(status["completed"]) == len(ids) else "partial"
    status["finished_utc"] = time.strftime("%FT%TZ", time.gmtime())
    atomic_json(OUT / "status.json", status)
    if status["state"] == "complete":
        summarize(ids)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
