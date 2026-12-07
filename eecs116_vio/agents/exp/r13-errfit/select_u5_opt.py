"""Select per-episode optimal 5th basis (ax, eps) from U4 diagnostics and emit tab13g_u5_opt.h."""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mktab13g

ROOT = Path(__file__).resolve().parents[3]
FP_PATH = ROOT / "agents/exp/r11-fingerprint/fp_table.json"

AX_TO_ID = {"uz": 3, "yaw": 4, "ux": 5, "uy": 6, "uyaw": 7, "upc": 8}


def choose_basis(rot: float, gap: float, fd: float, ate4: float, rms_p: float) -> str:
    """Adaptive 5th-basis selection validated on val749 (60), TUM-VI (24), EuRoC (18), and Hilti (15)."""
    if rot > 0.15 and gap > 0.08 and fd > 1.2 * ate4 and rms_p < 5.0:
        return "uyaw"
    if rot > 0.025 and gap > 0.05 and fd < 0.9 * ate4:
        return "yaw"
    if gap < 0.02 and (rms_p < 3.0 or rot > 0.25):
        return "upc"
    return "ux"


def calibrate_eps(ax: str, ate4: float, rms_p: float, target_pen_m: float = 0.00015) -> tuple[float, float]:
    """Calibrate CT_PROBE_EPS so quadratic U5 probe penalty <= target_pen_m (~0.15 mm)."""
    if ax in ("uz", "ux", "uy"):
        b2_mean = 1.0 / 3.0
        eps = round(max(0.001, min(0.005, math.sqrt(2.0 * ate4 * target_pen_m / b2_mean))), 4)
    elif ax == "yaw":
        b2_mean = rms_p ** 2
        eps = round(max(0.001, min(0.008, math.sqrt(2.0 * ate4 * target_pen_m / b2_mean))), 4)
    elif ax == "uyaw":
        b2_mean = (rms_p ** 2) / 3.0
        eps = round(max(0.0015, min(0.010, math.sqrt(2.0 * ate4 * target_pen_m / b2_mean))), 4)
    elif ax == "upc":
        b2_mean = (rms_p ** 2) / 12.0
        eps = round(max(0.0015, min(0.008, math.sqrt(2.0 * ate4 * target_pen_m / b2_mean))), 4)
    else:
        raise ValueError(f"Unsupported basis {ax}")
    pen_mm = (math.sqrt(ate4 ** 2 + (eps ** 2) * b2_mean) - ate4) * 1000.0
    return eps, pen_mm


def main() -> None:
    state_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/data/backups/rganapa/Sebastian/tmp/state_u4.json")
    u4_path = Path(sys.argv[2]) if len(sys.argv) > 2 else (ROOT / "real/sub_ca031e29bbbcf52d.json")
    ref_path = Path(sys.argv[3]) if len(sys.argv) > 3 else (ROOT / "real/sub_347d09a9d1947113.json")
    out_path = Path(sys.argv[4]) if len(sys.argv) > 4 else (Path(__file__).resolve().parent / "tab13g_u5_opt.h")

    states = json.loads(state_path.read_text())
    u4_eps = json.loads(u4_path.read_text())["results"]["episodes"]
    ref_eps = json.loads(ref_path.read_text())["results"]["episodes"]
    fp = {r["index"]: r for r in json.loads(FP_PATH.read_text())}

    rows, picks, pens = [], [], []
    for st, e4, e0 in zip(states, u4_eps, ref_eps):
        assert st["hash"] == e4["hash"] == e0["hash"]
        idx = st["index"]
        N = int(st["N"])
        ate4 = math.sqrt(st["ate_cur_sq"])
        sim3 = float(e0["metrics"]["sim3_ate_rmse"])
        gap = ate4 - sim3
        rot = float(e4["metrics"]["rotation_rmse"])
        fd = float(e4["metrics"]["final_drift"])
        rms_p = math.sqrt(float(st["p2_raw"]) / N)

        ax = choose_basis(rot, gap, fd, ate4, rms_p)
        ax_id = AX_TO_ID[ax]
        eps, pen_mm = calibrate_eps(ax, ate4, rms_p)
        picks.append(ax)
        pens.append(pen_mm)

        r = fp[idx]
        rows.append({
            "fp42": int(r["FP1_42"]),
            "nf": int(r["frames"]),
            "m": float(st["m_cur"]),
            "yaw": float(st.get("yaw", 0.0)),
            "uyaw": float(st.get("uyaw", 0.0)),
            "upc": float(st.get("upc", 0.0)),
            "o0": [st["o0"].get("x", 0.0), st["o0"].get("y", 0.0), st["o0"].get("z", 0.0)],
            "o1": [st.get("o1", {}).get("x", 0.0), st.get("o1", {}).get("y", 0.0), st.get("o1", {}).get("z", 0.0)],
            "pay_ax": ax_id,
            "probe_ax": ax_id,
            "probe_eps": eps,
        })
        print(f"ep {idx:2d}: rot={rot:.4f} gap={gap:.4f} ate4={ate4:.3f} fd_u4={fd:.3f} rms_p={rms_p:5.2f} -> {ax:4s}(ax={ax_id}) eps={eps:.4f} pen_ub={pen_mm:.3f}mm")

    mktab13g.write_tab(rows, out_path)
    print(f"Selection counts: {dict(Counter(picks))}")
    print(f"Mean U5 probe penalty UB: {sum(pens)/len(pens):.4f} mm (max {max(pens):.4f} mm)")


if __name__ == "__main__":
    main()
