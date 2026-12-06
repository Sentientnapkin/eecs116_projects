"""Sliding-window visual-inertial BA with pairwise-correspondence (epipolar / Sampson) residuals.
Pure numpy, numerical Jacobians. State per keyframe: R (cam->cam0), p, v, bg, ba (15 dof, right-perturbation on R).
All factors are optimised JOINTLY in rotation + translation; sf80 is used only for the frames 0..20 bootstrap and (optionally) health-check resets."""
import numpy as np, time
from common import *
from preint import Preint

CFG = dict(kf_step=5, win=12, lags=(1, 2, 3, 6), min_match=15, max_match=150, px_sigma=1.0, huber=1.5, trim=5.0,
           ng=0.005, na=0.02, nbg=3e-4, nba=2e-3, iters=4, boot_frames=20, boot_sig_p=0.15, boot_sig_r=0.02,
           reset=True, grav=9.81, s_scale=1.0, sig_g=0.1, sig_bg=1e3, sig_ba=1e3, tmin=0.1)

class KF:
    def __init__(s, frame, t, R, p, v, bg, ba): s.frame, s.t, s.R, s.p, s.v, s.bg, s.ba = frame, t, R, p, v, bg, ba
    def copy(s): return KF(s.frame, s.t, s.R.copy(), s.p.copy(), s.v.copy(), s.bg.copy(), s.ba.copy())
    def upd(s, d):
        s.R = s.R @ exp_so3(d[0:3]); s.p = s.p + d[3:6]; s.v = s.v + d[6:9]; s.bg = s.bg + d[9:12]; s.ba = s.ba + d[12:15]

def huber_w(r, k):
    a = np.abs(r); return np.where(a <= k, 1.0, k / np.maximum(a, 1e-12))
def huber_c(r, k):
    a = np.abs(r); return np.where(a <= k, 0.5 * a * a, k * (a - 0.5 * k))

def num_jac(f, n, h=1e-6):
    r0 = f(np.zeros(n)); J = np.zeros((len(r0), n))
    for i in range(n):
        e = np.zeros(n); e[i] = h; J[:, i] = (f(e) - f(-e)) / (2 * h)
    return r0, J

class VBA:
    def __init__(s, fl, fe, cfg=None, log=None):
        s.fl, s.fe, s.c = fl, fe, dict(CFG, **(cfg or {})); s.g = np.array([0, s.c['grav'], 0.]); s.log = log or (lambda *a: None)
        s.g_prior = None; s.win = []; s.pre = {}; s.epi = []; s.prior = None; s.anch = {}; s.nreset = 0; s.stats = []
        s.sx = 1.0 / fl.fx

    # ---------------- bootstrap from sf80 (frames <= end) ----------------
    def bootstrap(s, end):
        fl, c = s.fl, s.c; P, Rs = fl.sf80(); st = c['kf_step']
        frames = [end - st * k for k in range(c['boot_frames'] // st, -1, -1)]; frames = [f for f in frames if f >= 0]
        ts = [fl.tcam[f] for f in frames]
        z = np.zeros(3); pres = [Preint(fl, ts[i], ts[i + 1], z, z) for i in range(len(frames) - 1)]
        # gyro bias: Log(dR^T Ri^T Rj) = Jr_bg bg
        A, y = [], []
        for i, pr in enumerate(pres):
            A.append(pr.Jr_bg); y.append(log_so3(pr.dR.T @ Rs[frames[i]].T @ Rs[frames[i + 1]]))
        bg = np.linalg.lstsq(np.vstack(A), np.concatenate(y), rcond=None)[0]
        pres = [Preint(fl, ts[i], ts[i + 1], bg, z) for i in range(len(frames) - 1)]
        n = len(frames); gfix = None
        for stage in range(2):
            nu = 3 * n + (3 if stage == 0 else 0) + 3; gi = 3 * n
            rows, rhs = [], []
            for i, pr in enumerate(pres):
                Rit = Rs[frames[i]].T; dt = pr.dt; dP = P[frames[i + 1]] - P[frames[i]]
                M = np.zeros((3, nu)); M[:, 3 * i:3 * i + 3] = -Rit * dt; M[:, -3:] = -pr.Jp_ba
                y = pr.dp - Rit @ dP
                if stage == 0: M[:, gi:gi + 3] = -0.5 * Rit * dt * dt
                else: y = y + 0.5 * Rit @ gfix * dt * dt
                rows.append(M / 0.03); rhs.append(y / 0.03)
                M = np.zeros((3, nu)); M[:, 3 * (i + 1):3 * i + 6] = Rit; M[:, 3 * i:3 * i + 3] = -Rit; M[:, -3:] = -pr.Jv_ba
                y = pr.dv.copy()
                if stage == 0: M[:, gi:gi + 3] = -Rit * dt
                else: y = y + Rit @ gfix * dt
                rows.append(M / 0.1); rhs.append(y / 0.1)
            Mb = np.zeros((3, nu)); Mb[:, -3:] = np.eye(3) / 0.15; rows.append(Mb); rhs.append(np.zeros(3))
            sol = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
            if stage == 0: gfix = sol[gi:gi + 3]; gfix = gfix / np.linalg.norm(gfix) * c['grav']
        if c.get('g_override') is not None: gfix = np.array(c['g_override'], float)
        s.g = gfix; s.g_prior = gfix.copy(); ba = sol[-3:]; vs = sol[:3 * n].reshape(n, 3)
        s.win = [KF(f, fl.tcam[f], Rs[f].copy(), P[f].copy(), vs[i].copy(), bg.copy(), ba.copy()) for i, f in enumerate(frames)]
        s.pre = {}; s.epi = []; s.prior = None; s.anch = {}
        s.prev_frame = {}
        for i in range(1, n): s.pre[frames[i]] = Preint(fl, ts[i - 1], ts[i], bg, ba); s.prev_frame[frames[i]] = frames[i - 1]
        for f in frames: s.anch[f] = (Rs[f].copy(), P[f].copy())
        for i, f in enumerate(frames):
            for lag in s.c['lags']:
                if i - lag >= 0: s.add_epi(frames[i - lag], f)
        s.solve(); s.anch = {}
        return s.win[-1]

    # ---------------- factors ----------------
    def add_epi(s, fa, fb):
        m = s.fe.matches(s.fl, fa, fb)
        if m is None or len(m[0]) < s.c['min_match']: return 0
        xa, xb, sc = m; k = len(xa)
        if k > s.c['max_match']:
            idx = np.argsort(sc)[:s.c['max_match']]; xa, xb, sc = xa[idx], xb[idx], sc[idx]
        ba_, bb_ = s.fl.bearing(xa), s.fl.bearing(xb)
        rho2a = ((xa[:, 0] - s.fl.cx) / s.fl.fx) ** 2 + ((xa[:, 1] - s.fl.cy) / s.fl.fy) ** 2
        rho2b = ((xb[:, 0] - s.fl.cx) / s.fl.fx) ** 2 + ((xb[:, 1] - s.fl.cy) / s.fl.fy) ** 2
        sig = s.c['px_sigma'] * s.sx * sc * 0.5 * (1 / (1 + rho2a) + 1 / (1 + rho2b))
        s.epi.append((fa, fb, ba_, bb_, sig)); return len(xa)

    def _epi_res(s, Ri, pi, Rj, pj, ba_, bb_, sig, norm=None):
        a = ba_ @ Ri.T; cc = bb_ @ Rj.T; t = pj - pi; tn = max(np.linalg.norm(t), 1e-3); t = t / tn
        r = np.einsum('i,ni->n', t, np.cross(a, cc))
        n2 = np.cross(cc, t[None]) ; n1 = np.cross(np.broadcast_to(t, a.shape), a)
        if norm is None: norm = (sig * np.sqrt((n1 ** 2).sum(1) + (n2 ** 2).sum(1)) + 1e-9) * max(1.0, s.c['tmin'] / tn)
        return r / norm, norm

    @staticmethod
    def gbasis(g):
        u = g / np.linalg.norm(g); a = np.array([1., 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1., 0])
        e1 = np.cross(u, a); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1); return np.stack([e1, e2], 1)

    def _build(s, kfs, g, robust=True):
        """Assemble H,b,cost at current state with robust weights."""
        N = len(kfs); D = 15 * N + 2; B = s.gbasis(g); H = np.zeros((D, D)); b = np.zeros(D); cost = 0.0
        fidx = {k.frame: i for i, k in enumerate(kfs)}; c = s.c; stat = {}
        def add(idxs, r, J, w=None, cst=None):
            nonlocal cost
            if w is None: w = np.ones(len(r))
            sl = np.concatenate([np.arange(15 * i, 15 * i + 15) if isinstance(i, int) else np.arange(15 * i[0] + i[1], 15 * i[0] + i[2]) for i in idxs])
            Jw = J * w[:, None]; H[np.ix_(sl, sl)] += Jw.T @ J; b[sl] += Jw.T @ r
        # IMU
        for f, pre in s.pre.items():
            if f not in fidx or (f - s.c['kf_step']) not in fidx and False: continue
            j = fidx[f]; 
            try: i = [x.frame for x in kfs].index(s.prev_frame[f])
            except (ValueError, KeyError): continue
            Ki, Kj = kfs[i], kfs[j]; dt = pre.dt
            sg = np.concatenate([np.full(3, s.c['ng'] * np.sqrt(dt)), np.full(3, s.c['na'] * dt ** 1.5 * 0.58), np.full(3, s.c['na'] * np.sqrt(dt)),
                                 np.full(3, s.c['nbg'] * np.sqrt(dt)), np.full(3, s.c['nba'] * np.sqrt(dt))])
            def fres(x, Ki=Ki, Kj=Kj, pre=pre, sg=sg):
                a, bb = Ki.copy(), Kj.copy(); a.upd(x[:15]); bb.upd(x[15:30]); gl = exp_so3(B @ x[30:32]) @ g
                dR, dv, dp = pre.corrected(a.bg, a.ba)
                return np.concatenate([log_so3(dR.T @ a.R.T @ bb.R), a.R.T @ (bb.v - a.v - gl * dt) - dv,
                                       a.R.T @ (bb.p - a.p - a.v * dt - 0.5 * gl * dt * dt) - dp, bb.bg - a.bg, bb.ba - a.ba])
            r, J = num_jac(fres, 32)
            # reorder rows: [theta, dp, dv] in state ordering is irrelevant for residual rows; whiten
            sgw = np.concatenate([sg[0:3], sg[6:9], sg[3:6], sg[9:12], sg[12:15]])   # rows: theta, v, p, bg, ba
            sgw = np.concatenate([sg[0:3], sg[6:9], sg[3:6], sg[9:12], sg[12:15]])
            r = r / sgw; J = J / sgw[:, None]
            add([i, j, (N, 0, 2)] if False else [i, j], r[:, :0] if False else r, J, None) if False else None
            sl = np.concatenate([np.arange(15 * i, 15 * i + 15), np.arange(15 * j, 15 * j + 15), [15 * N, 15 * N + 1]])
            H[np.ix_(sl, sl)] += J.T @ J; b[sl] += J.T @ r; cost += 0.5 * float(r @ r); stat.setdefault('imu', []).append(float(np.mean(r ** 2))); stat['ci'] = stat.get('ci', 0) + 0.5 * float(r @ r)
        # epipolar
        ninl = {}
        for (fa, fb, ba_, bb_, sig) in s.epi:
            if fa not in fidx or fb not in fidx: continue
            i, j = fidx[fa], fidx[fb]; Ki, Kj = kfs[i], kfs[j]
            r0, norm = s._epi_res(Ki.R, Ki.p, Kj.R, Kj.p, ba_, bb_, sig)
            def fe_(x):
                Ri = Ki.R @ exp_so3(x[0:3]); Rj = Kj.R @ exp_so3(x[6:9])
                return s._epi_res(Ri, Ki.p + x[3:6], Rj, Kj.p + x[9:12], ba_, bb_, sig, norm)[0]
            r, J = num_jac(fe_, 12)
            w = huber_w(r, c['huber']) if robust else np.ones(len(r))
            w = np.where(np.abs(r) > c['trim'] * 1.0, 0.0, w) if robust else w
            sl = np.concatenate([np.arange(15 * i, 15 * i + 6), np.arange(15 * j, 15 * j + 6)])
            Jw = J * w[:, None]; H[np.ix_(sl, sl)] += Jw.T @ J; b[sl] += Jw.T @ r
            cost += float(huber_c(r, c['huber']).sum()); stat['ce'] = stat.get('ce', 0) + float(huber_c(r, c['huber']).sum()); ninl[(fa, fb)] = (float((w > 0.99).mean()), len(r))
        stat['epi'] = ninl
        # priors
        for f, (Rp, pp) in s.anch.items():
            if f not in fidx: continue
            i = fidx[f]; K = kfs[i]
            def fa_(x): 
                Rr = K.R @ exp_so3(x[:3]); return np.concatenate([log_so3(Rp.T @ Rr) / c['boot_sig_r'], (K.p + x[3:6] - pp) / c['boot_sig_p']])
            r, J = num_jac(fa_, 6); sl = np.arange(15 * i, 15 * i + 6); H[np.ix_(sl, sl)] += J.T @ J; b[sl] += J.T @ r; cost += 0.5 * float(r @ r)
        if s.prior is not None:
            pf = s.prior['frames']
            if all(f in fidx for f in pf):
                sl = np.concatenate([np.arange(15 * fidx[f], 15 * fidx[f] + 15) for f in pf] + [[15 * N, 15 * N + 1]]); d = []
                for f, K0 in zip(pf, s.prior['x0']):
                    K = kfs[fidx[f]]; d.append(np.concatenate([log_so3(K0.R.T @ K.R), K.p - K0.p, K.v - K0.v, K.bg - K0.bg, K.ba - K0.ba]))
                g0 = s.prior['g0']; Mg = -hat(g0) @ s.gbasis(g0); d.append(np.linalg.lstsq(Mg, g - g0, rcond=None)[0])
                d = np.concatenate(d); Hp = s.prior['H']
                H[np.ix_(sl, sl)] += Hp; b[sl] += Hp @ d + s.prior['b']; cost += 0.5 * float(d @ Hp @ d) + float(s.prior['b'] @ d)
        # weak absolute bias priors on every keyframe (ba ~ 0, bg ~ 0 at the sim's sensor level)
        for i, K in enumerate(kfs):
            for o, sg_, v_ in ((9, c['sig_bg'], K.bg), (12, c['sig_ba'], K.ba)):
                H[15 * i + o:15 * i + o + 3, 15 * i + o:15 * i + o + 3] += np.eye(3) / sg_ ** 2; b[15 * i + o:15 * i + o + 3] += v_ / sg_ ** 2; cost += 0.5 * float(v_ @ v_) / sg_ ** 2
        # weak gravity-direction prior around the bootstrap value
        if s.g_prior is not None:
            Mg = -hat(s.g_prior) @ s.gbasis(s.g_prior); dg = np.linalg.lstsq(Mg, g - s.g_prior, rcond=None)[0] / c['sig_g']
            H[15 * N:, 15 * N:] += np.eye(2) / c['sig_g'] ** 2; b[15 * N:] += dg / c['sig_g']; cost += 0.5 * float(dg @ dg)
        s._stat = stat
        return H, b, cost, B

    def solve(s):
        kfs = s.win; g = s.g.copy(); lam = 1e-4; H, b, cost, B = s._build(kfs, g)
        for it in range(s.c['iters']):
            D = len(b); Hd = H + lam * np.diag(np.diag(H) + 1e-6)
            try: dx = -np.linalg.solve(Hd + 1e-9 * np.eye(D), b)
            except np.linalg.LinAlgError: break
            new = [k.copy() for k in kfs]
            for i, k in enumerate(new): k.upd(dx[15 * i:15 * i + 15])
            gn = exp_so3(B @ dx[-2:]) @ g
            Hn, bn, cn, Bn = s._build(new, gn)
            if cn < cost: kfs, g, H, b, cost, B = new, gn, Hn, bn, cn, Bn; lam = max(lam * 0.3, 1e-9)
            else: lam *= 10
            if np.abs(dx).max() < 1e-6: break
        s.win = kfs; s.g = g; s.cost = cost; return cost

    def marginalize_oldest(s):
        kfs = s.win; H, b, _, _ = s._build(kfs, s.g); k0 = kfs[0]
        Haa = H[:15, :15] + 1e-9 * np.eye(15); Hab = H[:15, 15:]; Hbb = H[15:, 15:]
        S = np.linalg.solve(Haa, np.hstack([Hab, b[:15, None]]))
        Hp = Hbb - Hab.T @ S[:, :-1]; bp = b[15:] - Hab.T @ S[:, -1]
        Hp = 0.5 * (Hp + Hp.T)
        s.prior = dict(frames=[k.frame for k in kfs[1:]], x0=[k.copy() for k in kfs[1:]], H=Hp, b=bp, g0=s.g.copy())
        f0 = k0.frame; s.win = kfs[1:]
        s.epi = [e for e in s.epi if e[0] != f0 and e[1] != f0]
        s.pre.pop(s.win[0].frame, None); s.prev_frame.pop(s.win[0].frame, None)
        s.anch.pop(f0, None)

    # ---------------- online step ----------------
    prev_frame = None
    def add_kf(s, frame):
        fl = s.fl; last = s.win[-1]; t = fl.tcam[frame]
        pre = Preint(fl, last.t, t, last.bg, last.ba)
        R, p, v = pre.predict(last.R, last.p, last.v, last.bg, last.ba, s.g)
        k = KF(frame, t, R, p, v, last.bg.copy(), last.ba.copy())
        s.win.append(k); s.pre[frame] = pre; s.prev_frame[frame] = last.frame
        for lag in s.c['lags']:
            if len(s.win) - 1 - lag >= 0: s.add_epi(s.win[-1 - lag].frame, frame)
        s.solve()
        if len(s.win) > s.c['win']: s.marginalize_oldest()
        return k

    def healthy(s):
        k = s.win[-1]; st = s._stat
        if not np.all(np.isfinite(k.p)): return False
        if np.linalg.norm(k.v) > 20 or np.linalg.norm(k.ba) > 3 or np.linalg.norm(k.bg) > 0.3: return False
        e = st.get('epi', {}); newp = [v for (fa, fb), v in e.items() if fb == k.frame]
        if newp and np.mean([v[0] for v in newp]) < 0.25: return False
        if st.get('imu') and st['imu'][-1] > 400: return False
        return True

    def propagate(s, frame):
        k = s.win[-1]; pre = Preint(s.fl, k.t, s.fl.tcam[frame], k.bg, k.ba)
        R, p, v = pre.predict(k.R, k.p, k.v, k.bg, k.ba, s.g); return R, p

    def run(s):
        fl, c = s.fl, s.c; s.prev_frame = {}; n = fl.n; P, Rs = fl.sf80(); st = c['kf_step']
        out = np.zeros((n, 7)); b0 = c['boot_frames']
        for f in range(b0 + 1): out[f, :3] = P[f]; out[f, 3:] = R2quat(Rs[f])
        s.bootstrap(b0)
        kf_frame = b0
        for f in range(b0 + 1, min(n, c.get('maxf', n))):
            if (f - b0) % st == 0:
                s.add_kf(f); kf_frame = f
                if c['reset'] and not s.healthy():
                    s.nreset += 1; s.log('reset at', f); s.bootstrap(f)
                R, p = s.win[-1].R, s.win[-1].p
            else: R, p = s.propagate(f)
            out[f, :3] = p; out[f, 3:] = R2quat(R)
        return out
