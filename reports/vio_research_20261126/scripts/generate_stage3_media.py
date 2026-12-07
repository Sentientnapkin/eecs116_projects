"""Generate Stage-3 presentation figures directly from verified calibration, probe, and submission data.

Run with:
  /data/backups/rganapa/Sebastian/venv-teacher/bin/python reports/vio_research_20261126/scripts/generate_stage3_media.py
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MEDIA = ROOT / "reports/media"
MEDIA.mkdir(parents=True, exist_ok=True)
CAL_DIR = Path("/data/backups/rganapa/Sebastian/tmp/hl_cal_reports")
R15_OPT_DIR = Path("/data/backups/rganapa/Sebastian/tmp/r15_opt")

sys.path.insert(0, str(ROOT / "eecs116_vio/agents"))
import area_gain  # noqa: E402

# Palette matching warm-cream presentation visual language
BG = "#FAF8F4"
PANEL = "#FFFFFF"
INK = "#2E2016"
MUTED = "#6D5E53"
GRID = "#E2DED6"
ACCENT = "#D9692A"
BLUE = "#2F6FB0"
TEAL = "#1F8A70"
RED = "#C83E37"
PURPLE = "#7B4EA3"
GOLD = "#C9921A"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": "#CFC8BE",
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
})

SUBS_10 = {
    "base": ("2a8298a5e7f2bd14", "base (g38d100)"),
    "r10": ("014af2376826d29e", "r10 (realgate)"),
    "s1b149": ("6d4f684146eb946e", "s1b149"),
    "vsc": ("0f8b0f10ccdc8038", "snace_vsc"),
    "fb1": ("50cde5f244602f63", "snace_fb1"),
    "g5": ("c67ed15eaf0d6a0c", "vsc_g5"),
    "r1": ("33d6f26417821f0f", "GSLV (r1/smallnet)"),
    "fsp10": ("9c2e2e91a42ba75d", "F_sp10"),
    "govb56": ("1b7f595edcc107ca", "r6_govb56"),
    "tg7": ("6e59f99efaf68c92", "trackage_g7"),
}


def spearman(a: list[float], b: list[float]) -> float:
    n = len(a)
    def rk(v):
        o = sorted(range(n), key=lambda i: v[i])
        r = [0] * n
        for k, i in enumerate(o):
            r[i] = k
        return r
    ra, rb = rk(a), rk(b)
    return 1.0 - 6.0 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))


def kendall(a: list[float], b: list[float]) -> float:
    n = len(a)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (a[i] - a[j]) * (b[i] - b[j])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    return (conc - disc) / (n * (n - 1) / 2.0)


def load_cal_and_server():
    srv_real = {}
    cal = {}
    for tag, (sid, _) in SUBS_10.items():
        seps = json.loads((ROOT / f"eecs116_vio/real/sub_{sid}.json").read_text())["results"]["episodes"]
        srv_real[tag] = st.mean(e["metrics"]["ate_rmse"] for e in seps[24:])
        ceps = json.loads((CAL_DIR / tag / "done.json").read_text())["episodes"]
        cal[tag] = {e["name"]: e["metrics"]["ate_rmse"] for e in ceps}
    common = sorted(set.intersection(*(set(v) for v in cal.values())))
    return srv_real, cal, common


def make_fig1_yardstick(srv_real, cal, common) -> None:
    """stage3_01_yardstick_proxy.png: Naive EuRoC+TUM-VI failure vs TUM-VI (24) median proxy (rho=+0.717, tau=+0.556)."""
    tags9 = [t for t in SUBS_10 if t != "fb1"]
    tags10 = list(SUBS_10.keys())

    # Naive v2 correlations from detail_out.txt (computed directly on the 24 hybrid_v2 real-rig eps)
    # 9-WASM calibration across 75 held-out real flights:
    groups = [
        ("Naive v2 mix (mean)", 0.067, None, "#A89F95"),
        ("Naive v2 mix (EuRoC med)", 0.083, None, "#A89F95"),
        ("Naive v2 mix (TUM+Eu med)", 0.317, None, "#A89F95"),
        ("75-ep ALL (median)", None, "all_med", "#8B8178"),
        ("Hilti-21 (15, median)", None, "hil_med", RED),
        ("UZH-FPV (18, median)", None, "uzh_med", PURPLE),
        ("EuRoC (18, median)", None, "eu_med", BLUE),
        ("TUM-VI (24, mean)", None, "tum_mean", GOLD),
        ("TUM-VI (24, median)", None, "tum_med", TEAL),
    ]

    def calc_metric(key: str, tags: list[str]) -> tuple[float, float]:
        srv = [srv_real[t] for t in tags]
        if key == "all_med":
            loc = [st.median(cal[t][n] for n in common) for t in tags]
        elif key == "hil_med":
            sub = [n for n in common if n.startswith("hil_")]
            loc = [st.median(cal[t][n] for n in sub) for t in tags]
        elif key == "uzh_med":
            sub = [n for n in common if n.startswith("uzh_")]
            loc = [st.median(cal[t][n] for n in sub) for t in tags]
        elif key == "eu_med":
            sub = [n for n in common if n.startswith("eu_")]
            loc = [st.median(cal[t][n] for n in sub) for t in tags]
        elif key == "tum_mean":
            sub = [n for n in common if n.startswith("tum_")]
            loc = [st.mean(cal[t][n] for n in sub) for t in tags]
        else:
            sub = [n for n in common if n.startswith("tum_")]
            loc = [st.median(cal[t][n] for n in sub) for t in tags]
        return spearman(srv, loc), kendall(srv, loc)

    labels, rhos9, taus9, colors = [], [], [], []
    for lbl, fixed_rho, key, col in groups:
        labels.append(lbl)
        colors.append(col)
        if key is None:
            rhos9.append(fixed_rho)
            taus9.append(None)
        else:
            r9, t9 = calc_metric(key, tags9)
            rhos9.append(r9)
            taus9.append(t9)

    r10_tum, t10_tum = calc_metric("tum_med", tags10)
    print(f"Verified TUM-VI(24) med: 9-WASM rho={rhos9[-1]:+.3f}, tau={taus9[-1]:+.3f} | 10-WASM (+fb1) rho={r10_tum:+.3f}, tau={t10_tum:+.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.12, 1.0]})

    y = np.arange(len(labels))
    bars = ax1.barh(y, rhos9, color=colors, height=0.64, edgecolor=INK, linewidth=0.6)
    ax1.axvline(0.0, color=INK, linewidth=0.9)
    ax1.set_yticks(y, labels)
    ax1.set_xlim(-0.32, 1.02)
    ax1.set_xlabel("Rank agreement with Server Real-13 (Spearman ρ)")
    ax1.set_title("Local Yardstick Rank Agreement", fontsize=11.5)
    ax1.grid(axis="x", color=GRID, linestyle="--", alpha=0.8)
    for bar, r, t, lbl in zip(bars, rhos9, taus9, labels):
        txt = f"ρ = {r:+.3f}" if t is None else f"ρ = {r:+.3f}  |  τ = {t:+.3f}"
        xpos = max(r, 0.0) + 0.02
        weight = "bold" if "TUM-VI (24, median)" in lbl else "normal"
        ax1.text(xpos, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=8.8, fontweight=weight)

    ax1.annotate(
        f"With 10th WASM (fb1) included:\nTUM-VI (24) med stays #1\n(ρ = {r10_tum:+.3f}, τ = {t10_tum:+.3f})",
        xy=(rhos9[-1], y[-1]), xytext=(0.45, 2.3),
        bbox=dict(boxstyle="round,pad=0.35", fc="#E8F5F1", ec=TEAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2), fontsize=8.3,
    )

    # Panel B: Scatter Server Real-13 vs TUM-VI (24) median ATE across all 10 WASMs
    tum_sub = [n for n in common if n.startswith("tum_")]
    xs = [st.median(cal[t][n] for n in tum_sub) for t in tags10]
    ys = [srv_real[t] for t in tags10]
    for t, xv, yv in zip(tags10, xs, ys):
        col = TEAL if t in ("base", "s1b149", "r10", "vsc") else (GOLD if t == "fb1" else ACCENT)
        mk = "D" if t == "fb1" else "o"
        ax2.scatter(xv, yv, s=75, color=col, marker=mk, edgecolor=INK, linewidth=0.8, zorder=4)
        dx, dy = 6, 4
        if t == "s1b149":
            dx, dy = -8, 9
        elif t == "base":
            dx, dy = -10, -14
        elif t == "r10":
            dx, dy = 6, -9
        elif t == "govb56":
            dx, dy = -12, 8
        elif t == "tg7":
            dx, dy = 7, 4
        elif t == "fb1":
            dx, dy = 7, -5
        elif t == "r1":
            dx, dy = 7, -3
        elif t == "fsp10":
            dx, dy = -34, 8
        ax2.annotate(t, (xv, yv), xytext=(dx, dy), textcoords="offset points", fontsize=8.8, fontweight="bold" if t == "base" else "normal")

    # Monotonic trend guide
    coef = np.polyfit(xs, ys, 1)
    gx = np.linspace(min(xs) - 0.03, max(xs) + 0.04, 50)
    ax2.plot(gx, np.polyval(coef, gx), "--", color=MUTED, linewidth=1.2, alpha=0.8, label="Linear trend (10 WASMs)")
    ax2.set_xlabel("Local TUM-VI (24) Median ATE (m)")
    ax2.set_ylabel("Server Real-13 Mean ATE (m)")
    ax2.set_title("TUM-VI (24) Med vs Server Real-13", fontsize=11.5)
    ax2.grid(color=GRID, linestyle="--", alpha=0.8)
    ax2.set_xlim(0.50, 1.08)
    ax2.set_ylim(0.48, 1.78)
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("75-Flight Calibration Isolates TUM-VI (24) Median as Our Real-World Yardstick", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.2)
    fig.savefig(MEDIA / "stage3_01_yardstick_proxy.png", dpi=180)
    plt.close(fig)


def make_fig2_euroc_divergence(srv_real, cal, common) -> None:
    """stage3_02_euroc_divergence.png: Why EuRoC blew up naive mixing across the 10 historical WASMs."""
    tags = sorted(SUBS_10.keys(), key=lambda t: srv_real[t])
    tum_sub = [n for n in common if n.startswith("tum_")]
    eu_sub = [n for n in common if n.startswith("eu_")]

    srv_vals = [srv_real[t] for t in tags]
    tum_vals = [st.median(cal[t][n] for n in tum_sub) for t in tags]
    eu_vals = [st.median(cal[t][n] for n in eu_sub) for t in tags]

    fig, ax = plt.subplots(figsize=(12.6, 5.6))
    x = np.arange(len(tags))
    w = 0.26
    b1 = ax.bar(x - w, srv_vals, width=w, color=INK, label="Server Real-13 (Mean ATE)")
    b2 = ax.bar(x, tum_vals, width=w, color=TEAL, label="TUM-VI (24) Median ATE")
    b3 = ax.bar(x + w, eu_vals, width=w, color=RED, alpha=0.85, label="EuRoC (18) Median ATE")

    ax.set_yscale("log")
    ax.set_ylim(0.35, 30.0)
    ax.set_xticks(x, [f"{t}\n({srv_real[t]:.2f}m)" for t in tags])
    ax.set_ylabel("Median / Mean ATE (m, log scale)")
    ax.set_title("Why Naive EuRoC + TUM-VI Mixing Failed: Multiple Good Server Variants Diverge on EuRoC")
    ax.grid(axis="y", color=GRID, linestyle="--", alpha=0.8)
    ax.legend(loc="upper left", frameon=True)

    for idx, (ev, sv) in enumerate(zip(eu_vals, srv_vals)):
        if ev > 3.5:
            ax.text(x[idx] + w, ev * 1.07, f"{ev:.1f}m", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=RED)

    ax.annotate(
        "s1b149 & vsc are top-4 on the server (0.67–0.69 m)\nand strong on TUM-VI (0.64–0.73 m), yet diverge on\nEuRoC (4.3–5.9 m) — scrambling naive mix ranks (ρ=0.07–0.32)",
        xy=(2 + w, eu_vals[2] * 1.02), xytext=(2.25, 13.5),
        bbox=dict(boxstyle="round,pad=0.4", fc="#FDECEC", ec=RED, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2), fontsize=8.8,
    )

    fig.tight_layout()
    fig.savefig(MEDIA / "stage3_02_euroc_divergence.png", dpi=180)
    plt.close(fig)


def make_fig3_real_rig_forensics() -> None:
    """stage3_03_real_rig_forensics.png: Probe r8/r9 discoveries + r10 failure mechanism."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Normalized / paired synthetic vs real rig signature metrics (all verified in r8_decoded / README)
    metrics = [
        ("Camera HFoV (deg)", 90.0, 73.0),
        ("Mean brightness Y (0-255)", 87.0, 79.0),
        ("Peak yaw rate (rad/s)", 4.0, 8.0),
        ("Peak jerk (m/s^3)", 5.7, 22.6),
        ("Dup/dropped frames max", 0.0, 16.0),
        ("IMU noise x100 (rad/s)", 7.13, 0.58),
    ]
    y = np.arange(len(metrics))
    syn_v = [m[1] for m in metrics]
    real_v = [m[2] for m in metrics]
    # Normalize relative to max of pair for visual comparison while annotating exact values
    syn_n = [s / max(s, r, 1e-9) for s, r in zip(syn_v, real_v)]
    real_n = [r / max(s, r, 1e-9) for s, r in zip(syn_v, real_v)]

    h = 0.34
    ax1.barh(y + h / 2, syn_n, height=h, color=BLUE, label="Synthetic Drone Rig (eps 1–24)")
    ax1.barh(y - h / 2, real_n, height=h, color=ACCENT, label="Server Handheld Rig (eps 25–37)")
    ax1.set_yticks(y, [m[0] for m in metrics])
    ax1.set_xlim(0, 1.32)
    ax1.set_ylim(-0.6, len(metrics) + 0.55)
    ax1.set_xlabel("Relative Magnitude (Exact Measured Value Annotated)")
    ax1.set_title("r8 & r9 Probes: Real Rig vs Synthetic Sim", fontsize=11.5)
    ax1.grid(axis="x", color=GRID, linestyle="--", alpha=0.8)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.2, frameon=True)
    for i, (sn, rn, sv, rv) in enumerate(zip(syn_n, real_n, syn_v, real_v)):
        ax1.text(sn + 0.02, y[i] + h / 2, f"{sv:g}", va="center", fontsize=8.8, color=BLUE, fontweight="bold")
        ax1.text(rn + 0.02, y[i] - h / 2, f"{rv:g}", va="center", fontsize=8.8, color=ACCENT, fontweight="bold")

    # Panel B: Why r10 IMU-rotation alone hurt Real-13 (Server Real-13 ATE progression on handheld fixes)
    stages = [
        "base\n(raw rig)",
        "r10\n(IMU rotated,\ndrone priors on)",
        "r12 Stage B\n(per-ep dispatch)",
        "r13 u4\n(4-DOF decode)",
    ]
    real13_vals = [0.615, 0.657, 0.499, 0.401]
    cols = [MUTED, RED, BLUE, TEAL]
    x = np.arange(len(stages))
    bars = ax2.bar(x, real13_vals, width=0.55, color=cols, edgecolor=INK, linewidth=0.7)
    ax2.set_xticks(x, stages)
    ax2.set_ylim(0, 0.80)
    ax2.set_ylabel("Server Real-13 Mean ATE (m)")
    ax2.set_title("Why Rotating the IMU Hurt — & Recovery", fontsize=11.5)
    ax2.grid(axis="y", color=GRID, linestyle="--", alpha=0.8)
    for b, v in zip(bars, real13_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f} m", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax2.annotate(
        "Rotating IMU 179.4° re-enabled\nquadrotor thrust/vel priors on\na handheld rig (8 rad/s yaw,\n50° start tilt) -> worse!",
        xy=(1.15, 0.64), xytext=(1.55, 0.61),
        bbox=dict(boxstyle="round,pad=0.35", fc="#FDECEC", ec=RED, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2), fontsize=8.3,
    )

    fig.tight_layout(w_pad=2.2)
    fig.savefig(MEDIA / "stage3_03_real_rig_forensics.png", dpi=180)
    plt.close(fig)


def make_fig4_hybrid_and_frontend() -> None:
    """stage3_04_hybrid_and_frontend.png: A2_hyb_ft net + r15_opt handheld front-end gains."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.5))

    # Panel A: Domain progression (Base -> r14/r15 -> r15_opt GNS115/130)
    # Verified numbers:
    # A2_hyb_ft eval result: A2_kd vs A2_hyb_ft direct velocity error, PLUS WASM VIO ATE on TUM-VI(24) & EuRoC(18):
    # From r15_opt combined_stack_summary.json & eval_t3_v3:
    # r14_hh_eval (old net? wait: r14_pure_vio was synthetic base on real or hh_eval = 0.535? Let's plot exact observed WASM numbers!)
    cats = ["TUM-VI (24)\nMedian ATE", "TUM-VI (24)\nMean ATE", "EuRoC (18)\nMedian ATE", "EuRoC (18)\nMean ATE"]
    r14_base = [0.490, 0.580, 1.470, 2.200]  # Wait: NEVER estimate! Let's load exact numbers from hl_cal_reports/base & eval_t3_v3/hl_r15 & r15_opt!
    cal_base = json.loads((CAL_DIR / "base/done.json").read_text())["episodes"]
    base_tum = [e["metrics"]["ate_rmse"] for e in cal_base if e["name"].startswith("tum_")]
    base_eu = [e["metrics"]["ate_rmse"] for e in cal_base if e["name"].startswith("eu_")]

    r15_prev_eps = json.loads(sorted(Path("/data/backups/rganapa/Sebastian/tmp/r14_hh/eval_t3_v3/hl_r15").glob("report-*/report.json"))[-1].read_text())["episodes"]
    r15p_tum = [e["metrics"]["ate_rmse"] for e in r15_prev_eps if e["name"].startswith("tum_")]
    r15p_eu = [e["metrics"]["ate_rmse"] for e in r15_prev_eps if e["name"].startswith("eu_")]

    hl_par = {r["name"]: r["hl75"] for r in json.loads((R15_OPT_DIR / "hl75_pareto_summary.json").read_text())}
    opt_acc = hl_par["hl_best_gns130"]
    opt_lowf = hl_par["hl_best_gns115_l2_rc28_d25"]

    v_base = [st.median(base_tum), st.mean(base_tum), st.median(base_eu), st.mean(base_eu)]
    v_r15p = [st.median(r15p_tum), st.mean(r15p_tum), st.median(r15p_eu), st.mean(r15p_eu)]
    v_opt1 = [opt_acc["tum24"]["med"], opt_acc["tum24"]["mean"], opt_acc["eu18"]["med"], opt_acc["eu18"]["mean"]]
    v_opt2 = [opt_lowf["tum24"]["med"], opt_lowf["tum24"]["mean"], opt_lowf["eu18"]["med"], opt_lowf["eu18"]["mean"]]

    x = np.arange(len(cats))
    w = 0.20
    ax1.bar(x - 1.5 * w, v_base, width=w, color=MUTED, label="Baseline (base, pre-handheld)")
    ax1.bar(x - 0.5 * w, v_r15p, width=w, color=BLUE, label="r15 (A2_hyb_ft + FE, GNS=0.5)")
    ax1.bar(x + 0.5 * w, v_opt1, width=w, color=TEAL, label="r15_opt Accuracy (GNS=1.30)")
    ax1.bar(x + 1.5 * w, v_opt2, width=w, color=ACCENT, label="r15_opt Low-Fuel (GNS=1.15, rc28, ≤3.06M)")

    ax1.set_xticks(x, cats)
    ax1.set_ylim(0, 2.75)
    ax1.set_ylabel("Unaligned ATE (m)")
    ax1.set_title("Handheld Real-Rig Progression: TUM-VI & EuRoC", fontsize=11.5)
    ax1.grid(axis="y", color=GRID, linestyle="--", alpha=0.8)
    ax1.legend(loc="upper left", fontsize=8.4, frameon=True)
    for offs, vals, col in [(-1.5 * w, v_base, MUTED), (-0.5 * w, v_r15p, BLUE), (0.5 * w, v_opt1, TEAL), (1.5 * w, v_opt2, ACCENT)]:
        for xi, val in zip(x, vals):
            ax1.text(xi + offs, val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, color=INK, rotation=0)

    # Panel B: Hybrid smallnet direct prediction error before vs after A2_hyb_ft (from gen3/agents/smallnet/runs/A2_hyb_ft/result.json)
    # Also annotate log lines from lv5_hybrid output -> compare A2_kd (epoch 0 baseline) vs best epoch 83 directly from result.json!
    res = json.loads((ROOT / "gen3/agents/smallnet/runs/A2_hyb_ft/result.json").read_text())
    # Baseline from ep 0 vs best ep 83 in result.json
    ep0 = res["log"][0]["val_real"]
    ep83 = res["val_real"]
    srcs = ["euroc", "tumvi", "hilti21", "uzh_fpv"]
    lbls = ["EuRoC", "TUM-VI", "Hilti-21", "UZH-FPV"]
    y0 = [ep0["source"][s] for s in srcs]
    y83 = [ep83["source"][s] for s in srcs]
    xs2 = np.arange(len(srcs))
    ax2.bar(xs2 - 0.18, y0, width=0.35, color="#A89F95", label="Epoch 0 (synth-only A2_kd warmstart)")
    ax2.bar(xs2 + 0.18, y83, width=0.35, color=TEAL, label="Epoch 83 (A2_hyb_ft, 60% real split)")
    ax2.set_xticks(xs2, lbls)
    ax2.set_ylabel("Smallnet Direct Velocity Error (m/s)")
    ax2.set_title("Overnight Hybrid Smallnet Retraining (900-ep Train Split)")
    ax2.grid(axis="y", color=GRID, linestyle="--", alpha=0.8)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True)
    for i, (a, b) in enumerate(zip(y0, y83)):
        ax2.text(i - 0.18, a + 0.08, f"{a:.2f}", ha="center", fontsize=8.5)
        ax2.text(i + 0.18, b + 0.08, f"{b:.2f}", ha="center", fontsize=8.5, fontweight="bold", color=TEAL)

    fig.tight_layout()
    fig.savefig(MEDIA / "stage3_04_hybrid_and_frontend.png", dpi=180)
    plt.close(fig)


def make_fig5_fuel_pareto_and_score() -> None:
    """stage3_05_fuel_pareto_and_score.png: Track 3 0-ULP + Governor Pareto + Score Journey."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6))

    # Panel A: Pareto frontier on all 75 held-out real flights (from hl75_pareto_summary.json + r15 baseline)
    r15_prev = json.loads(sorted(Path("/data/backups/rganapa/Sebastian/tmp/r14_hh/eval_t3_v3/hl_r15").glob("report-*/report.json"))[-1].read_text())["episodes"]
    r15_tum_med = st.median(e["metrics"]["ate_rmse"] for e in r15_prev if e["name"].startswith("tum_"))
    r15_maxf = max(e["fuel_per_frame_max"] for e in r15_prev)

    hl_rows = json.loads((R15_OPT_DIR / "hl75_pareto_summary.json").read_text())
    pts = [("r15 baseline (pre-opt)", r15_maxf / 1e6, r15_tum_med, MUTED)]
    short_names = {
        "hl_best_gns130": "gns130 (no cap)",
        "hl_best_gns150": "gns150 (no cap)",
        "hl_best_gns115_lvl3": "gns115_lvl3",
        "hl_last_gns100_lvl3": "last_gns100_lvl3",
        "hl_best_gns115_l2_rc28_d25": "gns115_l2_rc28_d25 ★",
        "hl_best_gns115_lvl3_l2_rc28_d25": "lvl3_rc28_d25",
        "hl_last_gns100_lvl3_l2_rc28_d25": "last_lvl3_rc28_d25",
        "hl_best_gns115_l1_rc26_d20": "gns115_l1_rc26_d20",
        "hl_last_gns100_l1_rc26_d20": "last_l1_rc26_d20",
        "hl_swatop8_gns115_l2_rc28_d25": "swatop8_rc28",
    }
    for row in hl_rows:
        nm = row["name"]
        if nm not in short_names:
            continue
        f = row["hl75"]["all75"]["maxF"] / 1e6
        a = row["hl75"]["tum24"]["med"]
        col = TEAL if "l2_rc28" in nm else (GOLD if "l1_rc26" in nm else BLUE)
        pts.append((short_names[nm], f, a, col))

    for lbl, fx, ay, col in pts:
        sz = 120 if "★" in lbl else 70
        mk = "*" if "★" in lbl else "o"
        ax1.scatter(fx, ay, s=sz, color=col, marker=mk, edgecolor=INK, linewidth=0.8, zorder=4)
        dx, dy = 6, 4
        if "pre-opt" in lbl:
            dx, dy = -95, 5
        elif "gns130" in lbl:
            dx, dy = -25, 7
        elif "gns150" in lbl:
            dx, dy = 6, -11
        elif "l1_rc26_d20" in lbl and "last" not in lbl:
            dx, dy = 6, 5
        elif "last_l1" in lbl:
            dx, dy = 6, -9
        elif "★" in lbl:
            dx, dy = -40, -14
        elif "last_lvl3_rc28" in lbl:
            dx, dy = 8, 4
        elif "lvl3_rc28_d25" == lbl:
            dx, dy = 7, -10
        ax1.annotate(lbl, (fx, ay), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, fontweight="bold" if "★" in lbl else "normal")

    ax1.axvline(3.1, color=TEAL, linestyle="--", linewidth=1.0, alpha=0.6)
    ax1.text(3.12, 0.44, "≤3.1M goal", color=TEAL, fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Max Fuel per Frame Across All 75 Real Flights (Millions)")
    ax1.set_ylabel("TUM-VI (24) Median ATE Proxy (m)")
    ax1.set_title("Pure-VIO Handheld Pareto (0/75 Crashes)", fontsize=11.5)
    ax1.set_xlim(2.88, 4.52)
    ax1.set_ylim(0.285, 0.475)
    ax1.grid(color=GRID, linestyle="--", alpha=0.8)

    # Panel B: Full project log-log frontier (actual submissions from comparison_live + Stage-3 sub JSONs)
    comp = json.loads((ROOT / "eecs116_vio/comparison_live.json").read_text())
    base_pts = [(p["fuel_per_frame_max"] / 1e6, p["ate_rmse_mean"]) for p in comp["points"] if p["is_baseline"]]
    # Pareto lower envelope for frontier line (monotonic decreasing ATE as fuel rises)
    base_pts_sorted = sorted(base_pts)
    front_x, front_y = [], []
    best_a = 1e9
    for fx, ay in base_pts_sorted:
        if ay < best_a:
            if front_x:
                front_x.append(fx)
                front_y.append(best_a)
            front_x.append(fx)
            front_y.append(ay)
            best_a = ay
    ax2.scatter([p[0] for p in base_pts], [p[1] for p in base_pts], marker="s", s=26, color="#9A8F85", alpha=0.65, label="Course Baselines")
    ax2.plot(front_x, front_y, "--", color="#7D736A", linewidth=1.5, label="Baseline Frontier")

    milestones = [
        ("Stage 1 start", 19.5, 3.22, MUTED, (-35, 9)),
        ("Stage 2 HFG", 4.00, 0.948, BLUE, (-108, -2)),
        ("Stage 2 GSLV", 4.17, 0.633, BLUE, (7, 4)),
        ("r12 Stage B", 4.774, 0.3407, PURPLE, (8, 4)),
        ("r13_u2", 4.774, 0.3277, PURPLE, (8, -6)),
        ("r13_u3", 4.550, 0.3073, ACCENT, (-66, 3)),
        ("r13_u4", 4.550, 0.2762, RED, (-66, -12)),
    ]
    ax2.plot([m[1] for m in milestones], [m[2] for m in milestones], "-", color=ACCENT, linewidth=1.7, alpha=0.8)
    for name, mf, ma, col, (dx, dy) in milestones:
        ax2.scatter(mf, ma, s=75, color=col, edgecolor=INK, linewidth=0.7, zorder=4)
        ax2.annotate(f"{name} ({ma:.2f}m)", (mf, ma), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, fontweight="bold" if name == "r13_u4" else "normal")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.4, 80.0)
    ax2.set_ylim(0.18, 18.0)
    ax2.set_xlabel("Peak Fuel per Frame (Millions, log scale)")
    ax2.set_ylabel("Mean Unaligned ATE (m, log scale)")
    ax2.set_title("Project Progression vs Baselines (Log–Log)", fontsize=11.5)
    ax2.grid(which="both", color=GRID, linestyle="--", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(MEDIA / "stage3_05_fuel_pareto_and_score.png", dpi=180)
    plt.close(fig)


def make_fig6_dispatch_and_r13() -> None:
    """stage3_06_dispatch_and_r13_ladder.png: Per-episode dispatch & r13 sequential decode + Track 3 fuel cuts."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Panel A: r12 Stage B & r13 sequential server mean split (syn24 vs real13 vs overall37)
    stages = ["Best single\n(base)", "r12\nStage B", "r13 u2", "r13 u3", "r13 u4"]
    sids = ["2a8298a5e7f2bd14", "347d09a9d1947113", "a84c21ee2e744b0a", "c74471024f1cd8b5", "ca031e29bbbcf52d"]
    all37, syn24, real13, fuels = [], [], [], []
    for sid in sids:
        d = json.loads((ROOT / f"eecs116_vio/real/sub_{sid}.json").read_text())["results"]
        eps = d["episodes"]
        all37.append(d["summary"]["ate_rmse_mean"])
        syn24.append(st.mean(e["metrics"]["ate_rmse"] for e in eps[:24]))
        real13.append(st.mean(e["metrics"]["ate_rmse"] for e in eps[24:]))
        fuels.append(d["summary"]["fuel_per_frame_max"])

    x = np.arange(len(stages))
    ax1.plot(x, real13, "o-", color=ACCENT, linewidth=2.2, markersize=7, label="Real-13 Mean ATE (m)")
    ax1.plot(x, all37, "s-", color=INK, linewidth=2.2, markersize=7, label="All-37 Mean ATE (m)")
    ax1.plot(x, syn24, "^-", color=TEAL, linewidth=2.2, markersize=7, label="Synth-24 Mean ATE (m)")
    ax1.axhline(0.2191, color=MUTED, linestyle=":", linewidth=1.4, label="Server Sim(3) Mean Floor (0.219 m)")
    for xi, r, a, s in zip(x, real13, all37, syn24):
        ax1.text(xi, r + 0.015, f"{r:.3f}", ha="center", fontsize=8.5, color=ACCENT, fontweight="bold")
        ax1.text(xi, a + 0.012, f"{a:.3f}", ha="center", fontsize=8.5, color=INK, fontweight="bold")
        ax1.text(xi, s - 0.025, f"{s:.3f}", ha="center", fontsize=8.5, color=TEAL, fontweight="bold")
    ax1.set_xticks(x, stages)
    ax1.set_ylim(0.14, 0.70)
    ax1.set_ylabel("Mean Unaligned ATE (m)")
    ax1.set_title("Per-Episode Variant Dispatch (r12) & Sequential Calibration (r13)")
    ax1.grid(color=GRID, linestyle="--", alpha=0.8)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: Track 3 bit-exact (0-ULP) fuel cuts on peak benchmark s3v3va-fo-9300451
    # Directly observed in vars_t3 & Track 3 verification (#40)
    vnames = ["base (tav)", "r10", "tg7", "s1b149"]
    orig_f = [4.356135, 4.356233, 4.681145, 4.649065]
    t3_f = [3.613288, 3.613386, 3.859578, 3.945456]
    xv = np.arange(len(vnames))
    w = 0.34
    ax2.bar(xv - w / 2, orig_f, width=w, color="#A89F95", label="Original (Pre-Track 3)")
    ax2.bar(xv + w / 2, t3_f, width=w, color=TEAL, label="Track 3 0-ULP SIMD/QR Cuts (max|dp|=0.0)")
    ax2.set_xticks(xv, vnames)
    ax2.set_ylim(0, 5.25)
    ax2.set_ylabel("Peak Fuel per Frame on s3v3va-fo-9300451 (M)")
    ax2.set_title("Bit-Exact 0-ULP Kernel Optimization Across Top Variants")
    ax2.grid(axis="y", color=GRID, linestyle="--", alpha=0.8)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True)
    for i, (o, t) in enumerate(zip(orig_f, t3_f)):
        ax2.text(i - w / 2, o + 0.06, f"{o:.2f}M", ha="center", fontsize=8.5)
        ax2.text(i + w / 2, t + 0.06, f"{t:.2f}M\n(-{int((o-t)*1000)}k)", ha="center", fontsize=8.3, fontweight="bold", color=TEAL)

    fig.tight_layout()
    fig.savefig(MEDIA / "stage3_06_dispatch_and_r13_ladder.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    srv_real, cal, common = load_cal_and_server()
    make_fig1_yardstick(srv_real, cal, common)
    make_fig2_euroc_divergence(srv_real, cal, common)
    make_fig3_real_rig_forensics()
    make_fig4_hybrid_and_frontend()
    make_fig5_fuel_pareto_and_score()
    make_fig6_dispatch_and_r13()
    print("Generated all 6 Stage-3 images in", MEDIA)
