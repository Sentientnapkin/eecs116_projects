import numpy as np
from common import *

class Preint:
    """IMU preintegration t0->t1 (camera frame) at linearization biases (bg0,ba0) with first-order bias Jacobians."""
    def __init__(s, fl, t0, t1, bg0, ba0):
        s.t0, s.t1, s.dt = t0, t1, t1 - t0; s.bg0, s.ba0 = bg0.copy(), ba0.copy()
        ti = fl.timu; m = (ti > t0) & (ti < t1)
        knots = np.concatenate([[t0], ti[m], [t1]]); mid = 0.5 * (knots[1:] + knots[:-1]); dts = np.diff(knots)
        w = np.stack([np.interp(mid, ti, fl.gyr[:, i]) for i in range(3)], 1)
        a = np.stack([np.interp(mid, ti, fl.acc[:, i]) for i in range(3)], 1)
        eps = 1e-4; E = np.eye(3) * eps
        bgs = np.vstack([bg0, bg0 + E]).reshape(-1, 3) if False else np.concatenate([[bg0], bg0 + E, np.tile(bg0, (3, 1))])
        bas = np.concatenate([[ba0], np.tile(ba0, (3, 1)), ba0 + E])
        B = 7; dR = np.tile(np.eye(3), (B, 1, 1)); dv = np.zeros((B, 3)); dp = np.zeros((B, 3))
        for k in range(len(dts)):
            wk = w[k] - bgs; ak = a[k] - bas; h = dts[k]
            dp = dp + dv * h + 0.5 * np.einsum('bij,bj->bi', dR, ak) * h * h
            dv = dv + np.einsum('bij,bj->bi', dR, ak) * h
            dR = dR @ exp_so3_b(wk * h)
        s.dR, s.dv, s.dp = dR[0], dv[0], dp[0]
        s.Jr_bg = np.stack([log_so3(dR[0].T @ dR[1 + i]) for i in range(3)], 1) / eps
        s.Jv_bg = (dv[1:4] - dv[0]).T / eps; s.Jp_bg = (dp[1:4] - dp[0]).T / eps
        s.Jv_ba = (dv[4:7] - dv[0]).T / eps; s.Jp_ba = (dp[4:7] - dp[0]).T / eps
    def corrected(s, bg, ba):
        dbg = bg - s.bg0; dba = ba - s.ba0
        dR = s.dR @ exp_so3(s.Jr_bg @ dbg)
        return dR, s.dv + s.Jv_bg @ dbg + s.Jv_ba @ dba, s.dp + s.Jp_bg @ dbg + s.Jp_ba @ dba
    def predict(s, R, p, v, bg, ba, g):
        dR, dv, dp = s.corrected(bg, ba)
        return R @ dR, p + v * s.dt + 0.5 * g * s.dt ** 2 + R @ dp, v + g * s.dt + R @ dv
