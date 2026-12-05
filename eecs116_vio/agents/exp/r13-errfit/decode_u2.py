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


def solve_joint_ls(state: dict) -> dict:
    """Solve joint least-squares over [dm = m - 1, o0_{ax in solved_axes}] and update predicted ATE^2 / FD^2."""
    N = int(state["N"])
    out = dict(state)
    solved = list(out["axes"].keys())
    k = 1 + len(solved)
    G = np.zeros((k, k), dtype=np.float64)
    rhs = np.zeros(k, dtype=np.float64)
    G[0, 0] = state["p2_raw"]
    rhs[0] = -state["pe_raw"]
    for j, ax in enumerate(solved, 1):
        d = out["axes"][ax]
        G[0, j] = G[j, 0] = d["sum_p_raw"]
        G[j, j] = float(N)
        rhs[j] = -d["sum_e_raw"]

    w = np.linalg.solve(G, rhs)
    dm = float(w[0])
    m_next = 1.0 + dm
    o0_next = {ax: float(w[j]) for j, ax in enumerate(solved, 1)}

    ate_next_sq = max(0.0, state["ate0"] ** 2 - float(rhs @ w) / N)
    fd_next_sq: float | None = None
    if all(out["axes"][ax].get("elast_raw") is not None and out["axes"][ax].get("plast_raw") is not None for ax in solved):
        fd_next_sq = state["fd0"] ** 2 + 2.0 * dm * state["ple_raw"] + (dm ** 2) * state["pl2_raw"]
        for ax in solved:
            d = out["axes"][ax]
            oa = o0_next[ax]
            fd_next_sq += 2.0 * oa * (d["elast_raw"] + dm * d["plast_raw"]) + oa * oa
        fd_next_sq = max(0.0, fd_next_sq)

    out["m_cur"] = m_next
    out["o0"] = o0_next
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
        states_in = json.loads(Path(sys.argv[2]).read_text())
        u_new = json.loads(Path(sys.argv[3]).read_text())["results"]["episodes"]
        ax = sys.argv[4]
        out_path = Path(sys.argv[5])
        states_out = []
        ates_old, ates_pred = [], []
        for st, e_new in zip(states_in, u_new):
            assert st["hash"][:12] == e_new["hash"][:12]
            ate_old = float(e_new["metrics"]["ate_rmse"])
            st_new = decode_axis_probe(st, e_new["metrics"], ax, eps=0.001)
            assert st_new["ok"], f"ep {st['index']} {ax} decode failed"
            states_out.append(st_new)
            ates_old.append(ate_old)
            ates_pred.append(math.sqrt(st_new["ate_cur_sq"]))
            o_str = " ".join(f"c{k}={v:+.4f}" for k, v in st_new["o0"].items())
            print(f"{st['index']:2d} m {st['m_cur']:.5f}->{st_new['m_cur']:.5f} {o_str} ate {ate_old:.4f} -> {math.sqrt(st_new['ate_cur_sq']):.4f}")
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
