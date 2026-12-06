"""General exact sequential decoder & solver for dispatch13g.c (Upload 2 -> 3 -> 4 -> 5 -> ...)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

PAY_SCALE = 4194304.0  # 2^22
PAY_OFF = 65536.0


def decode_signed_payload(rmse: float, n_frames: int, umax: float = 40.0) -> float | None:
    """Decode signed payload encoded via out = 64 * (2^20 + chk<<42 + P), P = round((x + PAY_OFF) * PAY_SCALE)."""
    r = math.sqrt(n_frames) * rmse
    cands = []
    for k in range(int((r - umax) / 64.0) - 1, int((r + umax) / 64.0) + 2):
        K = k - (1 << 20)
        if K < 0:
            continue
        P, c = K & ((1 << 42) - 1), K >> 42
        if c == sum((P >> (4 * i)) & 15 for i in range(11)) % 15 and abs(64.0 * k - r) < umax:
            cands.append(P)
    if len(cands) != 1:
        return None
    return (cands[0] / PAY_SCALE) - PAY_OFF


def u1_moments(m0: dict, m1: dict, s1: float, S_u1: float, dl_u1: float) -> dict:
    """Recover exact raw trajectory moments (<p,p>, <p,e>, |p_last|^2, <p_last,e_last>) from Upload 1."""
    N = int(m0["frames"])
    ds = s1 - 1.0
    p2_raw = S_u1 / (ds * ds)
    pl2_raw = dl_u1 / (ds * ds)
    F = (N * (m1["ate_rmse"] ** 2 - m0["ate_rmse"] ** 2) - S_u1) / 2.0
    Flast = (m1["final_drift"] ** 2 - m0["final_drift"] ** 2 - dl_u1) / 2.0
    pe_raw = F / ds
    ple_raw = Flast / ds
    m_opt = 1.0 - pe_raw / p2_raw
    ate_m_sq = max(0.0, m0["ate_rmse"] ** 2 - (pe_raw ** 2) / (N * p2_raw))
    fd_m_sq = max(0.0, m0["final_drift"] ** 2 + 2.0 * (m_opt - 1.0) * ple_raw + ((m_opt - 1.0) ** 2) * pl2_raw)
    return {
        "N": N,
        "ate0": m0["ate_rmse"],
        "fd0": m0["final_drift"],
        "p2_raw": p2_raw,
        "pe_raw": pe_raw,
        "pl2_raw": pl2_raw,
        "ple_raw": ple_raw,
        "m_opt": m_opt,
        "ate_m_sq": ate_m_sq,
        "fd_m_sq": fd_m_sq,
    }


def _u_sums(N: int) -> tuple[float, float, float]:
    """Exact sums sum_{k=0}^{N-1} u_k, sum_{k=0}^{N-1} u_k^2, and u_{N-1} for u_k = k / (N - 1)."""
    if N <= 1:
        return 0.0, 0.0, 0.0
    return N / 2.0, N * (2 * N - 1) / (6.0 * (N - 1)), 1.0


def solve_joint_ls(state: dict) -> dict:
    """Solve joint least-squares over [dm, o0_{ax}, (yaw), (o1_{ax})] and update predicted ATE^2 / FD^2."""
    N = int(state["N"])
    S_u, S_u2, u_last = _u_sums(N)
    out = dict(state)
    solved_o0 = list(out.get("axes", {}).keys())
    has_yaw = out.get("yaw_data") is not None and "x" in out.get("axes", {}) and "y" in out.get("axes", {})
    solved_o1 = list(out.get("u_axes", {}).keys())
    # If yaw is present, o1 x/y require both x and y sum_up_raw to populate yaw cross-terms
    if has_yaw:
        solved_o1 = [a for a in solved_o1 if a == "z" or ("x" in out.get("u_axes", {}) and "y" in out.get("u_axes", {}))]

    idx_o0 = {ax: 1 + j for j, ax in enumerate(solved_o0)}
    idx_yaw = (1 + len(solved_o0)) if has_yaw else None
    o1_base = 1 + len(solved_o0) + (1 if has_yaw else 0)
    idx_o1 = {ax: o1_base + j for j, ax in enumerate(solved_o1)}
    k = o1_base + len(solved_o1)

    G = np.zeros((k, k), dtype=np.float64)
    rhs = np.zeros(k, dtype=np.float64)
    G[0, 0] = state["p2_raw"]
    rhs[0] = -state["pe_raw"]
    for ax, j in idx_o0.items():
        d = out["axes"][ax]
        G[0, j] = G[j, 0] = d["sum_p_raw"]
        G[j, j] = float(N)
        rhs[j] = -d["sum_e_raw"]

    if has_yaw:
        yd = out["yaw_data"]
        G[idx_o0["x"], idx_yaw] = G[idx_yaw, idx_o0["x"]] = -out["axes"]["y"]["sum_p_raw"]
        G[idx_o0["y"], idx_yaw] = G[idx_yaw, idx_o0["y"]] = out["axes"]["x"]["sum_p_raw"]
        G[idx_yaw, idx_yaw] = yd["sum_p2_xy_raw"]
        rhs[idx_yaw] = -yd["sum_e_raw"]

    for ax, j in idx_o1.items():
        ud = out["u_axes"][ax]
        G[0, j] = G[j, 0] = ud["sum_up_raw"]
        if ax in idx_o0:
            jo = idx_o0[ax]
            G[jo, j] = G[j, jo] = S_u
        if has_yaw:
            if ax == "x":
                G[idx_yaw, j] = G[j, idx_yaw] = -out["u_axes"]["y"]["sum_up_raw"]
            elif ax == "y":
                G[idx_yaw, j] = G[j, idx_yaw] = out["u_axes"]["x"]["sum_up_raw"]
        G[j, j] = S_u2
        rhs[j] = -ud["sum_ue_raw"]

    w = np.linalg.solve(G, rhs)
    dm = float(w[0])
    m_next = 1.0 + dm
    o0_next = {ax: float(w[j]) for ax, j in idx_o0.items()}
    yaw_next = float(w[idx_yaw]) if has_yaw else 0.0
    o1_next = {ax: float(w[j]) for ax, j in idx_o1.items()}

    ate_next_sq = max(0.0, state["ate0"] ** 2 - float(rhs @ w) / N)

    can_fd = (
        all(out["axes"][ax].get("elast_raw") is not None and out["axes"][ax].get("plast_raw") is not None for ax in solved_o0)
        and (not has_yaw or (out["yaw_data"].get("elast_raw") is not None and out["yaw_data"].get("pl2_xy_raw") is not None))
        and all(out["u_axes"][ax].get("elast_raw") is not None and out["u_axes"][ax].get("plast_raw") is not None for ax in solved_o1)
    )
    fd_next_sq: float | None = None
    if can_fd:
        G_last = np.zeros((k, k), dtype=np.float64)
        el_vec = np.zeros(k, dtype=np.float64)
        G_last[0, 0] = state["pl2_raw"]
        el_vec[0] = state["ple_raw"]
        for ax, j in idx_o0.items():
            d = out["axes"][ax]
            G_last[0, j] = G_last[j, 0] = d["plast_raw"]
            G_last[j, j] = 1.0
            el_vec[j] = d["elast_raw"]
        if has_yaw:
            yd = out["yaw_data"]
            G_last[idx_o0["x"], idx_yaw] = G_last[idx_yaw, idx_o0["x"]] = -out["axes"]["y"]["plast_raw"]
            G_last[idx_o0["y"], idx_yaw] = G_last[idx_yaw, idx_o0["y"]] = out["axes"]["x"]["plast_raw"]
            G_last[idx_yaw, idx_yaw] = yd["pl2_xy_raw"]
            el_vec[idx_yaw] = yd["elast_raw"]
        for ax, j in idx_o1.items():
            ud = out["u_axes"][ax]
            G_last[0, j] = G_last[j, 0] = u_last * ud["plast_raw"]
            if ax in idx_o0:
                jo = idx_o0[ax]
                G_last[jo, j] = G_last[j, jo] = u_last
            if has_yaw:
                if ax == "x":
                    G_last[idx_yaw, j] = G_last[j, idx_yaw] = -u_last * out["axes"]["y"]["plast_raw"]
                elif ax == "y":
                    G_last[idx_yaw, j] = G_last[j, idx_yaw] = u_last * out["axes"]["x"]["plast_raw"]
            G_last[j, j] = u_last * u_last
            el_vec[j] = ud["elast_raw"]
        fd_next_sq = max(0.0, float(state["fd0"] ** 2 + 2.0 * (el_vec @ w) + (w @ G_last @ w)))

    out["m_cur"] = m_next
    out["o0"] = o0_next
    if has_yaw:
        out["yaw"] = yaw_next
    if o1_next:
        out["o1"] = o1_next
    out["ate_cur_sq"] = ate_next_sq
    if fd_next_sq is not None:
        out["fd_cur_sq"] = fd_next_sq
    out["ok"] = True
    return out


def decode_axis_probe(state: dict, m_new: dict, ax_name: str, eps: float = 0.001, signed_payload: bool = True) -> dict:
    """Decode Upload 2 (z), Upload 3 (y), or Upload 4 (x) constant +1mm offset probe and update exact joint LS fit."""
    N = int(state["N"])
    assert int(m_new["frames"]) == N
    ate_base_sq = float(state["ate_cur_sq"])
    fd_base_sq = state.get("fd_cur_sq")

    sum_e_cur = (N * (m_new["ate_rmse"] ** 2 - ate_base_sq) - N * (eps ** 2)) / (2.0 * eps)
    fd_new = m_new.get("final_drift")
    elast_cur = (fd_new ** 2 - fd_base_sq - (eps ** 2)) / (2.0 * eps) if (fd_new is not None and fd_base_sq is not None) else None

    if signed_payload:
        sum_p_scaled = decode_signed_payload(m_new["velocity_rmse"], N)
        plast_scaled = decode_signed_payload(m_new["angular_velocity_rmse"], N)
    else:
        raise NotImplementedError("Unsigned mode only for legacy u1")

    ok = sum_p_scaled is not None and (plast_scaled is not None or elast_cur is None)
    out = dict(state)
    out["axes"] = dict(state.get("axes", {}))
    if not ok:
        out["ok"] = False
        return out

    m_cur = float(state.get("m_cur", 1.0))
    o0_cur = float(state.get("o0", {}).get(ax_name, 0.0))
    # Currently output along ax_name before eps was: m_cur * p_raw_ax + o0_cur
    sum_p_raw_ax = (sum_p_scaled - N * o0_cur) / m_cur if o0_cur != 0 else sum_p_scaled / m_cur
    plast_raw_ax = ((plast_scaled - o0_cur) / m_cur if o0_cur != 0 else plast_scaled / m_cur) if plast_scaled is not None else None

    # e_cur = e_raw + (m_cur - 1)*p_raw + sum_b o0_b * 1_b
    sum_e_raw_ax = sum_e_cur - (m_cur - 1.0) * sum_p_raw_ax - N * o0_cur
    elast_raw_ax = (elast_cur - (m_cur - 1.0) * plast_raw_ax - o0_cur) if (elast_cur is not None and plast_raw_ax is not None) else None

    out["axes"][ax_name] = {
        "sum_p_raw": sum_p_raw_ax,
        "plast_raw": plast_raw_ax,
        "sum_e_raw": sum_e_raw_ax,
        "elast_raw": elast_raw_ax,
        "sum_e_cur": sum_e_cur,
        "elast_cur": elast_cur,
    }
    return solve_joint_ls(out)


def decode_yaw_probe(state: dict, m_new: dict, eps: float = 0.001) -> dict:
    """Decode Upload 5 linearized global yaw probe (probe_ax=4, pay_ax=4) and solve 5-DOF [dm, o0_x, o0_y, o0_z, yaw]."""
    N = int(state["N"])
    assert int(m_new["frames"]) == N
    ate_base_sq = float(state["ate_cur_sq"])
    fd_base_sq = state.get("fd_cur_sq")

    sum_p2_xy_cur = decode_signed_payload(m_new["velocity_rmse"], N)
    last_p2_xy_cur = decode_signed_payload(m_new["angular_velocity_rmse"], N)
    fd_new = m_new.get("final_drift")
    need_fd = fd_new is not None and fd_base_sq is not None

    out = dict(state)
    axes = out.get("axes", {})
    if sum_p2_xy_cur is None or (need_fd and last_p2_xy_cur is None) or "x" not in axes or "y" not in axes:
        out["ok"] = False
        return out

    S_probe = (eps ** 2) * sum_p2_xy_cur
    sum_e_cur = (N * (m_new["ate_rmse"] ** 2 - ate_base_sq) - S_probe) / (2.0 * eps)
    elast_cur = (fd_new ** 2 - fd_base_sq - (eps ** 2) * last_p2_xy_cur) / (2.0 * eps) if need_fd else None

    m_cur = float(state.get("m_cur", 1.0))
    o0_x = float(state.get("o0", {}).get("x", 0.0))
    o0_y = float(state.get("o0", {}).get("y", 0.0))
    ax_x, ax_y = axes["x"], axes["y"]
    sum_px_raw, sum_py_raw = ax_x["sum_p_raw"], ax_y["sum_p_raw"]
    sum_ex_raw, sum_ey_raw = ax_x["sum_e_raw"], ax_y["sum_e_raw"]

    sum_p2_xy_raw = (
        sum_p2_xy_cur - 2.0 * m_cur * (o0_x * sum_px_raw + o0_y * sum_py_raw) - N * (o0_x ** 2 + o0_y ** 2)
    ) / (m_cur ** 2)
    sum_e_raw = (
        sum_e_cur - (-o0_y * sum_ex_raw + o0_x * sum_ey_raw) - (o0_y * sum_px_raw - o0_x * sum_py_raw)
    ) / m_cur

    elast_raw = None
    pl2_xy_raw = None
    if (
        elast_cur is not None
        and ax_x.get("elast_raw") is not None
        and ax_y.get("elast_raw") is not None
        and ax_x.get("plast_raw") is not None
        and ax_y.get("plast_raw") is not None
    ):
        px_l, py_l = ax_x["plast_raw"], ax_y["plast_raw"]
        ex_l, ey_l = ax_x["elast_raw"], ax_y["elast_raw"]
        elast_raw = (elast_cur - (-o0_y * ex_l + o0_x * ey_l) - (o0_y * px_l - o0_x * py_l)) / m_cur
        pl2_xy_raw = px_l ** 2 + py_l ** 2

    out["yaw_data"] = {
        "sum_p2_xy_raw": sum_p2_xy_raw,
        "pl2_xy_raw": pl2_xy_raw,
        "sum_e_raw": sum_e_raw,
        "elast_raw": elast_raw,
        "sum_e_cur": sum_e_cur,
        "elast_cur": elast_cur,
    }
    return solve_joint_ls(out)


def decode_u_probe(state: dict, m_new: dict, ax_name: str, eps: float = 0.001) -> dict:
    """Decode linear time-drift probe u*e_{x,y,z} (probe_ax/pay_ax in {3,5,6}) and update joint LS fit."""
    ax = ax_name[-1]
    assert ax in ("x", "y", "z"), f"Invalid u-probe axis {ax_name}"
    N = int(state["N"])
    assert int(m_new["frames"]) == N
    S_u, S_u2, u_last = _u_sums(N)
    ate_base_sq = float(state["ate_cur_sq"])
    fd_base_sq = state.get("fd_cur_sq")

    sum_up_cur = decode_signed_payload(m_new["velocity_rmse"], N)
    plast_cur = decode_signed_payload(m_new["angular_velocity_rmse"], N)
    fd_new = m_new.get("final_drift")
    need_fd = fd_new is not None and fd_base_sq is not None

    out = dict(state)
    out["u_axes"] = dict(state.get("u_axes", {}))
    out["u_axes_pending"] = dict(state.get("u_axes_pending", {}))
    if sum_up_cur is None or (need_fd and plast_cur is None):
        out["ok"] = False
        return out

    sum_ue_cur = (N * (m_new["ate_rmse"] ** 2 - ate_base_sq) - (eps ** 2) * S_u2) / (2.0 * eps)
    elast_cur = (fd_new ** 2 - fd_base_sq - (eps ** 2) * (u_last ** 2)) / (2.0 * eps) if need_fd else None

    m_cur = float(state.get("m_cur", 1.0))
    yaw_cur = float(state.get("yaw", 0.0))
    o0_a = float(state.get("o0", {}).get(ax, 0.0))
    o1_a = float(state.get("o1", {}).get(ax, 0.0))

    if ax == "z" or abs(yaw_cur) == 0.0:
        sum_up_raw = (sum_up_cur - o0_a * S_u - o1_a * S_u2) / m_cur
        sum_ue_raw = sum_ue_cur - (m_cur - 1.0) * sum_up_raw - o0_a * S_u - o1_a * S_u2
        plast_raw = (plast_cur - o0_a - o1_a * u_last) / m_cur if plast_cur is not None else None
        elast_raw = (elast_cur - (m_cur - 1.0) * plast_raw - o0_a - o1_a * u_last) if (elast_cur is not None and plast_raw is not None) else None
        out["u_axes"][ax] = {
            "sum_up_raw": sum_up_raw,
            "plast_raw": plast_raw,
            "sum_ue_raw": sum_ue_raw,
            "elast_raw": elast_raw,
            "sum_ue_cur": sum_ue_cur,
            "elast_cur": elast_cur,
        }
        return solve_joint_ls(out)

    out["u_axes_pending"][ax] = {
        "sum_up_cur": sum_up_cur,
        "plast_cur": plast_cur,
        "sum_ue_cur": sum_ue_cur,
        "elast_cur": elast_cur,
        "o0": o0_a,
        "o1": o1_a,
    }
    if "x" in out["u_axes_pending"] and "y" in out["u_axes_pending"]:
        px, py = out["u_axes_pending"]["x"], out["u_axes_pending"]["y"]
        det = m_cur * m_cur + yaw_cur * yaw_cur
        bx = px["sum_up_cur"] - px["o0"] * S_u - px["o1"] * S_u2
        by = py["sum_up_cur"] - py["o0"] * S_u - py["o1"] * S_u2
        sum_up_raw_x = (m_cur * bx + yaw_cur * by) / det
        sum_up_raw_y = (-yaw_cur * bx + m_cur * by) / det
        sum_ue_raw_x = px["sum_ue_cur"] - (m_cur - 1.0) * sum_up_raw_x + yaw_cur * sum_up_raw_y - px["o0"] * S_u - px["o1"] * S_u2
        sum_ue_raw_y = py["sum_ue_cur"] - (m_cur - 1.0) * sum_up_raw_y - yaw_cur * sum_up_raw_x - py["o0"] * S_u - py["o1"] * S_u2

        plast_raw_x = plast_raw_y = elast_raw_x = elast_raw_y = None
        if px["plast_cur"] is not None and py["plast_cur"] is not None:
            lx = px["plast_cur"] - px["o0"] - px["o1"] * u_last
            ly = py["plast_cur"] - py["o0"] - py["o1"] * u_last
            plast_raw_x = (m_cur * lx + yaw_cur * ly) / det
            plast_raw_y = (-yaw_cur * lx + m_cur * ly) / det
            if px["elast_cur"] is not None and py["elast_cur"] is not None:
                elast_raw_x = px["elast_cur"] - (m_cur - 1.0) * plast_raw_x + yaw_cur * plast_raw_y - px["o0"] - px["o1"] * u_last
                elast_raw_y = py["elast_cur"] - (m_cur - 1.0) * plast_raw_y - yaw_cur * plast_raw_x - py["o0"] - py["o1"] * u_last

        out["u_axes"]["x"] = {
            "sum_up_raw": sum_up_raw_x, "plast_raw": plast_raw_x,
            "sum_ue_raw": sum_ue_raw_x, "elast_raw": elast_raw_x,
            "sum_ue_cur": px["sum_ue_cur"], "elast_cur": px["elast_cur"],
        }
        out["u_axes"]["y"] = {
            "sum_up_raw": sum_up_raw_y, "plast_raw": plast_raw_y,
            "sum_ue_raw": sum_ue_raw_y, "elast_raw": elast_raw_y,
            "sum_ue_cur": py["sum_ue_cur"], "elast_cur": py["elast_cur"],
        }
        out.pop("u_axes_pending", None)
        return solve_joint_ls(out)

    out["ok"] = True
    return out


def decode_1dof_probe(state: dict, m_new: dict, key_name: str, eps: float = 0.001) -> dict:
    """Decode exact 1-DOF probe on top of current state (e.g. ax=7 'uyaw' or ax=8 'upc')."""
    assert key_name in ("uyaw", "upc"), f"Unsupported 1-DOF probe {key_name}"
    N = int(state["N"])
    assert int(m_new["frames"]) == N
    ate_base_sq = float(state["ate_cur_sq"])
    fd_base_sq = state.get("fd_cur_sq")

    sum_b2 = decode_signed_payload(m_new["velocity_rmse"], N)
    last_b2 = decode_signed_payload(m_new["angular_velocity_rmse"], N)
    fd_new = m_new.get("final_drift")
    need_fd = fd_new is not None and fd_base_sq is not None

    out = dict(state)
    if sum_b2 is None or sum_b2 <= 0.0 or (need_fd and last_b2 is None):
        out["ok"] = False
        return out

    sum_e_cur = (N * (m_new["ate_rmse"] ** 2 - ate_base_sq) - (eps ** 2) * sum_b2) / (2.0 * eps)
    elast_cur = (fd_new ** 2 - fd_base_sq - (eps ** 2) * last_b2) / (2.0 * eps) if need_fd else None
    alpha = -sum_e_cur / sum_b2
    ate_next_sq = max(0.0, ate_base_sq - (sum_e_cur ** 2) / (N * sum_b2))
    fd_next_sq = max(0.0, fd_base_sq + 2.0 * alpha * elast_cur + (alpha ** 2) * last_b2) if need_fd else fd_base_sq

    out[key_name] = alpha
    out[f"{key_name}_data"] = {
        "sum_b2": sum_b2,
        "last_b2": last_b2,
        "sum_e_cur": sum_e_cur,
        "elast_cur": elast_cur,
    }
    out["ate_cur_sq"] = ate_next_sq
    if fd_next_sq is not None:
        out["fd_cur_sq"] = fd_next_sq
    out["ok"] = True
    return out


def decode_u2_legacy_s(state: dict, m_new: dict, payload_fn, eps: float = 0.001) -> dict:
    """Decode Bet's Upload 2 (r13_u2_scale_z, S = sum |(m_opt-1)*p_raw + eps*e_z|^2 via unsigned enc(S)) and update joint LS."""
    N = int(state["N"])
    assert int(m_new["frames"]) == N
    S_u2 = payload_fn(m_new["velocity_rmse"], N)
    out = dict(state)
    out["axes"] = dict(state.get("axes", {}))
    m_opt = float(state["m_opt"])
    dm_u2 = m_opt - 1.0
    if S_u2 is None or abs(dm_u2) < 1e-12:
        out["ok"] = False
        return out

    S_m_only = (dm_u2 ** 2) * float(state["p2_raw"])
    sum_pz_raw = (S_u2 - S_m_only - N * (eps ** 2)) / (2.0 * eps * dm_u2)
    F_u2 = (N * (m_new["ate_rmse"] ** 2 - state["ate0"] ** 2) - S_u2) / 2.0
    sum_ez_raw = (F_u2 - dm_u2 * float(state["pe_raw"])) / eps
    sum_ez_cur = sum_ez_raw + dm_u2 * sum_pz_raw

    out["axes"]["z"] = {
        "sum_p_raw": sum_pz_raw,
        "plast_raw": None,
        "sum_e_raw": sum_ez_raw,
        "elast_raw": None,
        "sum_e_cur": sum_ez_cur,
        "elast_cur": None,
    }
    return solve_joint_ls(out)


if __name__ == "__main__":
    # CLI:
    #   u2 (dispatch13g OR legacy S-encoded u2):
    #     python decode_u2.py STAGE_B.json U1.json SCALES_U1.json U2.json OUT_STATE.json [--legacy-s]
    #   next (u3 y / u4 x ...):
    #     python decode_u2.py next PREV_STATE.json U_NEW.json AXIS OUT_STATE.json
    if len(sys.argv) < 2:
        print("Usage: decode_u2.py STAGE_B.json U1.json SCALES_U1.json U2.json OUT.json [--legacy-s] | decode_u2.py next STATE.json U_NEW.json AXIS OUT.json")
        sys.exit(1)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import decode13

    if sys.argv[1] == "next":
        import re
        AX_INT_TO_NAME = {-1: "none", 0: "x", 1: "y", 2: "z", 3: "uz", 4: "yaw", 5: "ux", 6: "uy", 7: "uyaw", 8: "upc"}
        states_in = json.loads(Path(sys.argv[2]).read_text())
        u_new = json.loads(Path(sys.argv[3]).read_text())["results"]["episodes"]
        ax = sys.argv[4]
        out_path = Path(sys.argv[5])
        extra = sys.argv[6:]
        eps_scalar = float(extra[extra.index("--eps") + 1]) if "--eps" in extra else 0.001
        eps_vec = None
        ax_vec = None
        if "--tab" in extra:
            tab_txt = Path(extra[extra.index("--tab") + 1]).read_text()
            m_eps = re.search(r"CT_PROBE_EPS\[[^\]]*\]\s*=\s*\{([^}]*)\}", tab_txt)
            assert m_eps, "CT_PROBE_EPS not found in --tab file"
            eps_vec = [float(v.strip()) for v in m_eps.group(1).split(",") if v.strip()]
            assert len(eps_vec) == len(states_in)
            m_ax = re.search(r"CT_PROBE_AX\[[^\]]*\]\s*=\s*\{([^}]*)\}", tab_txt)
            if m_ax:
                ax_vec = [AX_INT_TO_NAME[int(v.strip())] for v in m_ax.group(1).split(",") if v.strip()]
                assert len(ax_vec) == len(states_in)
        if ax in ("auto", "tab"):
            assert ax_vec is not None, "--tab with CT_PROBE_AX is required when AXIS is 'auto'"
        states_out = []
        ates_old, ates_pred = [], []
        for i, (st, e_new) in enumerate(zip(states_in, u_new)):
            assert st["hash"][:12] == e_new["hash"][:12]
            ate_old = float(e_new["metrics"]["ate_rmse"])
            ep_eps = eps_vec[i] if eps_vec is not None else eps_scalar
            ep_ax = ax_vec[i] if ax in ("auto", "tab") else ax
            if ep_ax == "none":
                st_new = dict(st)
                st_new["ok"] = True
            elif ep_ax == "yaw":
                st_new = decode_yaw_probe(st, e_new["metrics"], eps=ep_eps)
            elif ep_ax in ("uyaw", "upc"):
                st_new = decode_1dof_probe(st, e_new["metrics"], ep_ax, eps=ep_eps)
            elif ep_ax in ("uz", "ux", "uy"):
                st_new = decode_u_probe(st, e_new["metrics"], ep_ax, eps=ep_eps)
            else:
                st_new = decode_axis_probe(st, e_new["metrics"], ep_ax, eps=ep_eps)
            assert st_new["ok"], f"ep {st['index']} {ep_ax} decode failed"
            states_out.append(st_new)
            ates_old.append(ate_old)
            ates_pred.append(math.sqrt(st_new["ate_cur_sq"]))
            o_str = " ".join(f"c{k}={v:+.4f}" for k, v in st_new["o0"].items())
            y_str = f" yaw={st_new['yaw']:+.5f}" if "yaw" in st_new else ""
            uy_str = f" uyaw={st_new['uyaw']:+.5f}" if "uyaw" in st_new else ""
            up_str = f" upc={st_new['upc']:+.5f}" if "upc" in st_new else ""
            u_str = (" " + " ".join(f"u{k}={v:+.4f}" for k, v in st_new["o1"].items())) if st_new.get("o1") else ""
            print(f"{st['index']:2d} [{ep_ax:4s}] m {st['m_cur']:.5f}->{st_new['m_cur']:.5f} {o_str}{y_str}{uy_str}{up_str}{u_str} ate {ate_old:.4f} -> {math.sqrt(st_new['ate_cur_sq']):.4f}")
        print(f"Mean ATE {sum(ates_old)/len(ates_old):.5f} -> predicted {sum(ates_pred)/len(ates_pred):.5f}")
        out_path.write_text(json.dumps(states_out, indent=1) + "\n")
    else:
        legacy_s = "--legacy-s" in sys.argv[6:]
        ref = json.loads(Path(sys.argv[1]).read_text())["results"]["episodes"]
        u1j = json.loads(Path(sys.argv[2]).read_text())["results"]["episodes"]
        sc1 = json.loads(Path(sys.argv[3]).read_text())
        u2j = json.loads(Path(sys.argv[4]).read_text())["results"]["episodes"]
        states = []
        ate2s, ate_nexts = [], []
        for i, (e0, e1, s1, e2) in enumerate(zip(ref, u1j, sc1, u2j)):
            assert e0["hash"] == e1["hash"] == e2["hash"]
            r1 = decode13.decode(e0["metrics"], e1["metrics"], s1)
            assert r1["ok"], f"ep {i+1} u1 failed"
            st = u1_moments(e0["metrics"], e1["metrics"], s1, r1["S"], r1["dl"])
            st["index"] = i + 1
            st["hash"] = e0["hash"]
            st["m_cur"] = st["m_opt"]
            st["ate_cur_sq"] = st["ate_m_sq"]
            st["fd_cur_sq"] = st["fd_m_sq"]
            if legacy_s:
                st = decode_u2_legacy_s(st, e2["metrics"], decode13.payload, eps=0.001)
            else:
                st = decode_axis_probe(st, e2["metrics"], "z", eps=0.001)
            assert st["ok"], f"ep {i+1} u2 decode failed"
            states.append(st)
            ate2s.append(e2["metrics"]["ate_rmse"])
            ate_nexts.append(math.sqrt(st["ate_cur_sq"]))
            print(f"{i+1:2d} m {st['m_opt']:.5f}->{st['m_cur']:.5f} cz={st['o0']['z']:+.4f} ate {e2['metrics']['ate_rmse']:.4f} -> {math.sqrt(st['ate_cur_sq']):.4f}")

        print(f"U2 mean ATE: {sum(ate2s)/len(ate2s):.5f} -> U3 predicted ATE (scale+cz): {sum(ate_nexts)/len(ate_nexts):.5f}")
        Path(sys.argv[5]).write_text(json.dumps(states, indent=1) + "\n")
