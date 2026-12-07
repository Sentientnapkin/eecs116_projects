"""Render Stage-3 real-world presentation videos (1280x720 H.264 MP4 + PNG poster stills).

Run with:
  /data/backups/rganapa/Sebastian/venv-teacher/bin/python reports/vio_research_20261126/scripts/generate_stage3_videos.py
"""
from __future__ import annotations

import json
import math
import statistics as st
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from viobench.tools.datasets.storage import episodes

ROOT = Path(__file__).resolve().parents[3]
MEDIA = ROOT / "reports/media"
MEDIA.mkdir(parents=True, exist_ok=True)
VAL_DIR = Path("/data/backups/rganapa/Sebastian/tmp/hl_cal_val")
CAL_DIR = Path("/data/backups/rganapa/Sebastian/tmp/hl_cal_reports")
R15_OPT_EVALS = Path("/data/backups/rganapa/Sebastian/tmp/r15_opt/evals/stk_last_gns100_lvl3_l1_rc28_d25")

# BGR colors for OpenCV flight videos
BG = (244, 248, 250)      # #FAF8F4
INK = (22, 32, 46)        # #2E2016
GRID = (214, 222, 226)
CURVE_COLS = {
    "s1b149": (55, 62, 200),   # red
    "base": (130, 130, 130),   # gray
    "r10": (176, 111, 47),     # blue
    "r15_opt": (112, 138, 31), # teal-green
}


def find_tum(run_root: Path, ep_name: str) -> np.ndarray:
    hits = sorted(run_root.glob(f"**/logs/**/{ep_name}/estimate.tum"))
    assert hits, f"estimate.tum missing for {ep_name} under {run_root}"
    return np.loadtxt(hits[-1])


def render_flight_video(
    ep_name: str,
    out_mp4: Path,
    title: str,
    variants: list[tuple[str, str, Path]],
    stride: int = 2,
    fps: int = 25,
) -> None:
    """Render 1280x720 flight video: left=camera+FAST corners, right=top-down GT vs estimates + error curve."""
    zpath = VAL_DIR / f"{ep_name}.zip"
    ep = next(episodes([str(zpath)]))
    gt_full = ep.ground_truth_state()[:, :3]

    trajs = {}
    errs = {}
    ates = {}
    n = len(gt_full)
    for key, _, root in variants:
        est = find_tum(root, ep_name)[:, 1:4]
        trajs[key] = est
        n = min(n, len(est))

    gt = gt_full[:n]
    t_arr = ep.frame_times[:n] - ep.frame_times[0]
    for key, _, _ in variants:
        p = trajs[key][:n]
        trajs[key] = p
        e = np.linalg.norm(p - gt, axis=1)
        errs[key] = e
        ates[key] = float(np.sqrt(np.mean(e ** 2)))

    # Project top-down onto (x, z) or dominant horizontal plane of GT
    all_pts = np.vstack([gt] + [trajs[k] for k, _, _ in variants])
    # Choose horizontal axes with largest span among GT (typically x,y on TUM-VI/EuRoC world frame)
    spans = np.ptp(gt, axis=0)
    ax_a, ax_b = np.argsort(spans)[-2:]
    lo = np.array([all_pts[:, ax_a].min(), all_pts[:, ax_b].min()]) - 0.5
    hi = np.array([all_pts[:, ax_a].max(), all_pts[:, ax_b].max()]) + 0.5

    W, H = 1280, 720
    CAM_W, CAM_H = 640, 480
    MAP_X, MAP_Y, MAP_W, MAP_H = 660, 45, 600, 425
    scale = min((MAP_W - 40) / max(hi[0] - lo[0], 1e-3), (MAP_H - 40) / max(hi[1] - lo[1], 1e-3))
    ox = MAP_X + (MAP_W - (hi[0] - lo[0]) * scale) / 2.0
    oy = MAP_Y + MAP_H - (MAP_H - (hi[1] - lo[1]) * scale) / 2.0

    def to_px(q: np.ndarray) -> tuple[int, int]:
        return int(ox + (q[ax_a] - lo[0]) * scale), int(oy - (q[ax_b] - lo[1]) * scale)

    map_gt = np.array([to_px(q) for q in gt], dtype=np.int32)
    map_est = {k: np.array([to_px(q) for q in trajs[k]], dtype=np.int32) for k, _, _ in variants}

    # Timeline panel at bottom (spanning full width)
    GX, GY, GW, GH = 75, 520, 1170, 165
    emax = max(float(max(errs[k].max() for k, _, _ in variants)), 1.0)

    # Pre-draw static background canvas for speed
    base_canvas = np.full((H, W, 3), BG, dtype=np.uint8)
    # Header bar
    cv2.putText(base_canvas, title, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, INK, 2, cv2.LINE_AA)
    # Map box
    cv2.rectangle(base_canvas, (MAP_X, MAP_Y), (MAP_X + MAP_W, MAP_Y + MAP_H), (255, 255, 255), -1)
    cv2.rectangle(base_canvas, (MAP_X, MAP_Y), (MAP_X + MAP_W, MAP_Y + MAP_H), (195, 190, 182), 1)
    # 1m grid on map
    for gx_m in range(int(math.floor(lo[0])), int(math.ceil(hi[0])) + 1):
        p1, p2 = to_px(np.array([gx_m if ax_a == 0 else 0, gx_m if ax_a == 1 else 0, gx_m if ax_a == 2 else 0])), None
        px_x = int(ox + (gx_m - lo[0]) * scale)
        if MAP_X < px_x < MAP_X + MAP_W:
            cv2.line(base_canvas, (px_x, MAP_Y), (px_x, MAP_Y + MAP_H), GRID, 1)
    for gy_m in range(int(math.floor(lo[1])), int(math.ceil(hi[1])) + 1):
        px_y = int(oy - (gy_m - lo[1]) * scale)
        if MAP_Y < px_y < MAP_Y + MAP_H:
            cv2.line(base_canvas, (MAP_X, px_y), (MAP_X + MAP_W, px_y), GRID, 1)
    cv2.putText(base_canvas, "Top-Down Trajectory (Ground Truth = dark)", (MAP_X + 10, MAP_Y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, INK, 1, cv2.LINE_AA)

    # Timeline box
    cv2.rectangle(base_canvas, (GX, GY), (GX + GW, GY + GH), (255, 255, 255), -1)
    cv2.rectangle(base_canvas, (GX, GY), (GX + GW, GY + GH), (195, 190, 182), 1)
    for frac in (0.25, 0.5, 0.75):
        yy = int(GY + GH * (1.0 - frac))
        cv2.line(base_canvas, (GX, yy), (GX + GW, yy), GRID, 1)
        cv2.putText(base_canvas, f"{emax * frac:.1f}m", (14, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, INK, 1, cv2.LINE_AA)
    cv2.putText(base_canvas, f"{emax:.1f}m", (14, GY + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, INK, 1, cv2.LINE_AA)
    cv2.putText(base_canvas, "0.0m", (14, GY + GH), cv2.FONT_HERSHEY_SIMPLEX, 0.45, INK, 1, cv2.LINE_AA)
    cv2.putText(base_canvas, f"Unaligned Position Error Over Time (0 - {t_arr[-1]:.0f}s)", (GX, GY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.52, INK, 1, cv2.LINE_AA)

    fast = cv2.FastFeatureDetector_create(threshold=10, nonmaxSuppression=True)
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    config, frames = ep.adapt((CAM_W, CAM_H))
    last_canvas = None
    for k, (_, frame, _) in enumerate(ep.steps(frames)):
        if k >= n:
            break
        if k % stride != 0 and k != n - 1:
            continue
        canvas = base_canvas.copy()
        cam_bgr = cv2.cvtColor(np.ascontiguousarray(frame[..., :3]), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2GRAY)
        kps = fast.detect(cv2.resize(gray, (320, 240)), None)
        for kp in kps[:250]:
            cv2.circle(cam_bgr, (int(kp.pt[0] * 2), int(kp.pt[1] * 2)), 2, (40, 220, 180), -1)
        cv2.putText(cam_bgr, f"t = {t_arr[k]:5.1f}s | frame {k}/{n} | FAST={len(kps)}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        canvas[45:45 + CAM_H, 12:12 + CAM_W] = cam_bgr

        # Draw paths up to k
        cv2.polylines(canvas, [map_gt[:k + 1].reshape(-1, 1, 2)], False, INK, 3, cv2.LINE_AA)
        cv2.circle(canvas, tuple(map_gt[k]), 5, INK, -1, cv2.LINE_AA)
        for key, lbl, _ in variants:
            col = CURVE_COLS[key]
            pts = map_est[key][:k + 1]
            cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA)
            cv2.circle(canvas, tuple(pts[-1]), 5, col, -1, cv2.LINE_AA)

            # Error curve up to k
            xs_c = GX + (t_arr[:k + 1] / max(t_arr[-1], 1e-6)) * GW
            ys_c = GY + GH - (errs[key][:k + 1] / emax) * GH
            cpts = np.column_stack([xs_c, ys_c]).astype(np.int32)
            cv2.polylines(canvas, [cpts.reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA)

        # Legend & live error readout inside map top-right
        lx, ly = MAP_X + 12, MAP_Y + 46
        for key, lbl, _ in variants:
            col = CURVE_COLS[key]
            cv2.rectangle(canvas, (lx, ly - 10), (lx + 12, ly), col, -1)
            cv2.putText(canvas, f"{lbl}: err={errs[key][k]:.2f}m (ATE {ates[key]:.2f}m)", (lx + 18, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
            ly += 20

        proc.stdin.write(canvas.tobytes())
        last_canvas = canvas

    proc.stdin.close()
    assert proc.wait() == 0
    if last_canvas is not None:
        cv2.imwrite(str(out_mp4.with_suffix(".png")), last_canvas)
    print(f"Rendered {out_mp4.name} ({n} frames, stride={stride})")


def render_proxy_animation(out_mp4: Path) -> None:
    """Render 1280x720 animated walkthrough of the 10-WASM EuRoC divergence vs TUM-VI (24) median proxy."""
    SUBS = {
        "base": "2a8298a5e7f2bd14", "r10": "014af2376826d29e", "s1b149": "6d4f684146eb946e",
        "vsc": "0f8b0f10ccdc8038", "g5": "c67ed15eaf0d6a0c", "r1": "33d6f26417821f0f",
        "fsp10": "9c2e2e91a42ba75d", "govb56": "1b7f595edcc107ca", "tg7": "6e59f99efaf68c92",
        "fb1": "50cde5f244602f63",
    }
    order = ["base", "r10", "s1b149", "vsc", "g5", "r1", "fsp10", "govb56", "tg7", "fb1"]
    srv_real = {t: st.mean(e["metrics"]["ate_rmse"] for e in json.loads((ROOT / f"eecs116_vio/real/sub_{SUBS[t]}.json").read_text())["results"]["episodes"][24:]) for t in order}
    cal = {t: {e["name"]: e["metrics"]["ate_rmse"] for e in json.loads((CAL_DIR / t / "done.json").read_text())["episodes"]} for t in order}
    tum_names = sorted(k for k in cal["base"] if k.startswith("tum_"))
    eu_names = sorted(k for k in cal["base"] if k.startswith("eu_"))
    tum_med = {t: st.median(cal[t][n] for n in tum_names) for t in order}
    eu_med = {t: st.median(cal[t][n] for n in eu_names) for t in order}

    W, H = 1280, 720
    dpi = 100
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{W}x{H}", "-r", "24", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Reveal one WASM every 20 frames (200 frames = ~8.3s) + hold final summary 72 frames (3s) -> 11.3s
    per_w = 20
    hold = 72
    tot = len(order) * per_w + hold
    last_buf = None
    for f in range(tot):
        k_vis = min(len(order), f // per_w + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W / dpi, H / dpi), dpi=dpi)
        fig.patch.set_facecolor("#FAF8F4")
        fig.suptitle("Why Naive EuRoC + TUM-VI Mixing Failed vs TUM-VI (24) Median Yardstick", fontsize=16, fontweight="bold", y=0.96, color="#2E2016")

        # Left: EuRoC(18) median vs Server Real-13
        for idx in range(k_vis):
            t = order[idx]
            div = eu_med[t] > 3.5
            col = "#C83E37" if div else "#2F6FB0"
            ax1.scatter(srv_real[t], eu_med[t], s=110, color=col, edgecolor="#2E2016", lw=0.9, zorder=4)
            ax1.annotate(t, (srv_real[t], eu_med[t]), xytext=(6, 4), textcoords="offset points", fontsize=9.5, fontweight="bold" if div else "normal", color=col)
        ax1.axhline(3.5, color="#C83E37", ls="--", lw=1.0, alpha=0.6)
        ax1.set_yscale("log")
        ax1.set_xlim(0.55, 1.75)
        ax1.set_ylim(0.5, 22.0)
        ax1.set_xlabel("Server Real-13 Mean ATE (m)", fontsize=11)
        ax1.set_ylabel("EuRoC (18) Median ATE (m, log)", fontsize=11)
        ax1.set_title("EuRoC Diverges on Top Server Builds (Naive Mix ρ=0.07–0.32)", fontsize=11.5, fontweight="bold", color="#C83E37")
        ax1.grid(True, which="both", color="#E2DED6", ls="--", alpha=0.8)

        # Right: TUM-VI(24) median vs Server Real-13
        for idx in range(k_vis):
            t = order[idx]
            col = "#C9921A" if t == "fb1" else "#1F8A70"
            ax2.scatter(srv_real[t], tum_med[t], s=110, color=col, edgecolor="#2E2016", lw=0.9, zorder=4)
            dx, dy = (6, 4)
            if t == "s1b149": dx, dy = (6, -12)
            elif t == "base": dx, dy = (6, -2)
            ax2.annotate(t, (srv_real[t], tum_med[t]), xytext=(dx, dy), textcoords="offset points", fontsize=9.5, fontweight="bold" if t == "base" else "normal", color=col)
        ax2.set_xlim(0.55, 1.75)
        ax2.set_ylim(0.50, 1.10)
        ax2.set_xlabel("Server Real-13 Mean ATE (m)", fontsize=11)
        ax2.set_ylabel("TUM-VI (24) Median ATE (m)", fontsize=11)
        ax2.set_title("TUM-VI (24) Median Tracks Server Ranking (ρ=+0.717, τ=+0.556)", fontsize=11.5, fontweight="bold", color="#1F8A70")
        ax2.grid(True, color="#E2DED6", ls="--", alpha=0.8)

        if f >= (len(order) - 1) * per_w:
            fig.text(
                0.5, 0.025,
                "Evaluating 10 historical server WASMs across 75 held-out real flights isolated TUM-VI (24) median:\nSpearman ρ = +0.717, Kendall τ = +0.556 (9-WASM calibration) | ρ = +0.624 with fb1 included",
                ha="center", va="bottom", fontsize=10.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", fc="#E8F5F1", ec="#1F8A70", lw=1.2),
            )

        fig.tight_layout(rect=[0, 0.11, 1, 0.91], w_pad=2.5)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        proc.stdin.write(buf.tobytes())
        last_buf = buf.copy()
        plt.close(fig)

    proc.stdin.close()
    assert proc.wait() == 0
    if last_buf is not None:
        cv2.imwrite(str(out_mp4.with_suffix(".png")), cv2.cvtColor(last_buf, cv2.COLOR_RGBA2BGR))
    print(f"Rendered {out_mp4.name} ({tot} frames)")


if __name__ == "__main__":
    v_common = [
        ("s1b149", "s1b149 (pre-handheld)", CAL_DIR / "s1b149"),
        ("base", "base (g38d100)", CAL_DIR / "base"),
        ("r10", "r10 (imu-rot only)", CAL_DIR / "r10"),
        ("r15_opt", "r15_opt (hybrid + handheld)", R15_OPT_EVALS / "euroc18"),
    ]
    v_tum = [
        ("s1b149", "s1b149 (pre-handheld)", CAL_DIR / "s1b149"),
        ("base", "base (g38d100)", CAL_DIR / "base"),
        ("r10", "r10 (imu-rot only)", CAL_DIR / "r10"),
        ("r15_opt", "r15_opt (hybrid + handheld)", R15_OPT_EVALS / "tumvi24"),
    ]
    render_flight_video(
        "eu_V2_03_difficult_cam0_c0_cln",
        MEDIA / "stage3_vid_euroc_divergence.mp4",
        "EuRoC V2_03_difficult (Real Rig): Why s1b149 Diverges on EuRoC vs r15_opt",
        v_common, stride=2, fps=25,
    )
    render_flight_video(
        "tum_room5_cam0_c1_d1",
        MEDIA / "stage3_vid_tumvi_handheld_breakthrough.mp4",
        "TUM-VI room5 (Dark/Degraded Real Rig): 13x Error Cut with Hybrid + Handheld FE",
        v_tum, stride=2, fps=25,
    )
    render_flight_video(
        "tum_room6_cam1_c0_d1",
        MEDIA / "stage3_vid_tumvi_precision.mp4",
        "TUM-VI room6 (Handheld Yardstick Flight): Precision Tracking at Lower Fuel",
        v_tum[1:], stride=2, fps=25,
    )
    render_proxy_animation(MEDIA / "stage3_vid_10wasm_proxy_animation.mp4")
    print("All 4 Stage-3 videos complete!")
