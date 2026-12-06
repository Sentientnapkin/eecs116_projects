"""F4(b) fixed-lag keyframe GN smoother ORACLE (diagnostic only; uses GT gravity direction + the filter's own accepted tracks + filter poses as initial guess).
usage: smoother.py EPISODE_ZIP EVAL_FLIGHT_REPORT_DIR OUT.json [M=8] [PRIOR=1]"""
import sys, os, json, glob, numpy as np
sys.path.insert(0, '/dev/shm/sebastian-vio/viobench')
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import interpolate_poses, poses_to_matrices
zipf, rep, outf = sys.argv[1:4]; M = int(sys.argv[4]) if len(sys.argv) > 4 else 8; USEPRIOR = int(sys.argv[5]) if len(sys.argv) > 5 else 1
VP = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0; SLIDE = 2; PXS = 0.6; MAXL = 100
e = read_episode(zipf, frames='none'); name = os.path.basename(zipf)[:-4]
import zipfile
fxs = json.loads(zipfile.ZipFile(zipf).read(name + '/episode.json'))['config']['camera']['fx'] / 2.0
ft = e.frame_times; imu = e.imu; Tbc = np.asarray(e.T_body_camera); Tcb = np.linalg.inv(Tbc)
gt = e.ground_truth; tg = gt[:, 0]
Tb_gt = poses_to_matrices(interpolate_poses(tg, gt[:, 1:8], np.clip(ft, tg[0], tg[-1]))); Tc_gt = Tb_gt @ Tbc
Tc0inv = np.linalg.inv(Tc_gt[0]); GT = Tc0inv @ Tc_gt                       # camera k in cam0 frame
g_w = Tc0inv[:3, :3] @ np.array([0, 0, -9.81])
L = glob.glob(f'{rep}/logs/*/'); est = np.loadtxt(L[0] + 'estimate.tum'); nF = len(est)
def qm(q): return Rot.from_quat(q).as_matrix()
Test = np.tile(np.eye(4), (nF, 1, 1))
for i in range(nF): Test[i, :3, :3] = qm(est[i, 4:8]); Test[i, :3, 3] = est[i, 1:4]
# tracks
trk = []
for line in open(L[0] + 'stderr.txt'):
    if not line.startswith('TRK '): continue
    h, t = line.split('|'); h = h.split(); n = int(h[2])
    if int(h[3]) != 1: continue
    t = t.split(); fr = [int(t[3 * k]) for k in range(n)]; xy = [[float(t[3 * k + 1]), float(t[3 * k + 2])] for k in range(n)]
    trk.append((np.array(fr), np.array(xy)))
kfs = np.array(sorted({int(f) for fr, _ in trk for f in fr})); kfs = kfs[kfs < nF]
kidx = {int(f): i for i, f in enumerate(kfs)}
# preintegration between consecutive KFs (nominal bias 0) + numeric bias jacobians
def expm(w):
    th = np.linalg.norm(w)
    if th < 1e-9: return np.eye(3) + skew(w)
    K = skew(w / th); return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
def skew(w): return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
def logm(R): return Rot.from_matrix(R).as_rotvec()
ti = imu[:, 0]
def preint(ta, tb, bg, ba):
    s = np.searchsorted(ti, ta, 'right'); f = np.searchsorted(ti, tb, 'right')
    dR = np.eye(3); dv = np.zeros(3); dp = np.zeros(3); T = 0
    tprev = ta
    for k in range(s, f + 1):
        tk = min(ti[k], tb) if k < len(ti) else tb
        dt = tk - tprev
        if dt <= 0: continue
        a = imu[min(k, len(imu) - 1), 1:4] - ba; w = imu[min(k, len(imu) - 1), 4:7] - bg
        dp = dp + dv * dt + 0.5 * dR @ a * dt * dt; dv = dv + dR @ a * dt; dR = dR @ expm(w * dt); tprev = tk; T += dt
        if tk >= tb: break
    return dR, dv, dp, T
PI = {}
def getpi(i):
    if i in PI: return PI[i]
    ta, tb = ft[kfs[i]], ft[kfs[i + 1]]; z = np.zeros(3)
    d0 = preint(ta, tb, z, z); Jg = []; Ja = []; h = 1e-3
    for ax in range(3):
        b = np.zeros(3); b[ax] = h
        dg = preint(ta, tb, b, z); da = preint(ta, tb, z, b)
        Jg.append([logm(d0[0].T @ dg[0]) / h, (dg[1] - d0[1]) / h, (dg[2] - d0[2]) / h])
        Ja.append([logm(d0[0].T @ da[0]) / h, (da[1] - d0[1]) / h, (da[2] - d0[2]) / h])
    PI[i] = (d0, np.array(Jg), np.array(Ja)); return PI[i]   # Jg[ax][0/1/2] -> (rot, v, p) response per bias axis
SG_R, SG_V, SG_P = 0.0027 * 2, 0.011 * 2, 0.004 * 2
SG_BG, SG_BA = 0.004, 0.04   # bias drift between windows
def imu_res(Ri, pi_, vi, Rj, pj, vj, i, bg, ba):
    (dR, dv, dp, T), Jg, Ja = getpi(i)
    dRb = dR @ expm(Jg[:, 0].T @ bg + Ja[:, 0].T @ ba); dvb = dv + Jg[:, 1].T @ bg + Ja[:, 1].T @ ba; dpb = dp + Jg[:, 2].T @ bg + Ja[:, 2].T @ ba
    r0 = logm(dRb.T @ Ri.T @ Rj) / SG_R; r1 = (Ri.T @ (vj - vi - g_w * T) - dvb) / SG_V; r2 = (Ri.T @ (pj - pi_ - vi * T - 0.5 * g_w * T * T) - dpb) / SG_P
    return np.concatenate([r0, r1, r2])
# initial values for all KFs from the filter
Rb0 = np.zeros((len(kfs), 3, 3)); pb0 = np.zeros((len(kfs), 3)); vb0 = np.zeros((len(kfs), 3))
for i, f in enumerate(kfs):
    Tb = Test[f] @ Tcb; Rb0[i] = Tb[:3, :3]; pb0[i] = Tb[:3, 3]
for i in range(len(kfs)):
    a, b = max(i - 1, 0), min(i + 1, len(kfs) - 1); vb0[i] = (pb0[b] - pb0[a]) / (ft[kfs[b]] - ft[kfs[a]])
def cam_of(R, p): return R @ Tbc[:3, :3].T * 0 + R @ Tbc[:3, :3], R @ Tbc[:3, 3] + p   # camera orientation / position from body pose
def run():
    n = len(kfs); Rs = Rb0.copy(); ps = pb0.copy(); vs = vb0.copy(); bg = np.zeros(3); ba = np.zeros(3)
    prior = None   # (idx list, x*, Lp) on [KF blocks, bias]
    out_new = {}; out_old = {}
    # first anchor window
    j = M - 1
    while j < n:
        lo = j - M + 1; ks = list(range(lo, j + 1)); nk = len(ks)
        # init newest KFs not yet refined from filter (already in Rs/ps/vs for later ones = filter init)
        if prior is None:
            pass
        # tracks in window
        sel = []
        for fr, xy in trk:
            m = [(kidx[int(f)], xy[q]) for q, f in enumerate(fr) if int(f) in kidx and lo <= kidx[int(f)] <= j]
            if len(m) >= 3: sel.append(m)
        sel.sort(key=lambda m: -len(m)); sel = sel[:MAXL]
        # landmark init (midpoint) from current estimates
        lm0 = []
        for m in sel:
            A = np.zeros((3, 3)); b = np.zeros(3)
            for k, xy in m:
                Rc = Rs[k] @ Tbc[:3, :3]; pc = Rs[k] @ Tbc[:3, 3] + ps[k]; d = Rc @ np.array([xy[0], xy[1], 1.0]); d /= np.linalg.norm(d); Mm = np.eye(3) - np.outer(d, d)
                A += Mm; b += Mm @ pc
            try: lm0.append(np.linalg.solve(A + 1e-9 * np.eye(3), b))
            except Exception: lm0.append(np.zeros(3))
        lm0 = np.array(lm0); nl = len(sel)
        R0 = Rs[lo:j + 1].copy(); nx = 9 * nk + 6 + 3 * nl
        x0 = np.zeros(nx); x0[9 * nk + 6:] = lm0.ravel()
        for q, k in enumerate(ks): x0[9 * q + 3:9 * q + 6] = ps[k]; x0[9 * q + 6:9 * q + 9] = vs[k]
        x0[9 * nk:9 * nk + 3] = bg; x0[9 * nk + 3:9 * nk + 6] = ba
        QI = np.array([k - lo for m in sel for k, _ in m]); LI = np.array([l for l, m in enumerate(sel) for _ in m]); XY = np.array([xy for m in sel for _, xy in m]); Rbc3 = Tbc[:3, :3]
        def unpack(x):
            R = np.array([R0[q] @ expm(x[9 * q:9 * q + 3]) for q in range(nk)]); p = x[:9 * nk].reshape(nk, 9)[:, 3:6]; v = x[:9 * nk].reshape(nk, 9)[:, 6:9]
            return R, p, v, x[9 * nk:9 * nk + 3], x[9 * nk + 3:9 * nk + 6], x[9 * nk + 6:].reshape(nl, 3)
        def resf(x):
            R, p, v, g_, a_, lm = unpack(x); r = []
            for q in range(nk - 1): r.append(imu_res(R[q], p[q], v[q], R[q + 1], p[q + 1], v[q + 1], ks[q], g_, a_))
            Rc = R[QI] @ Rbc3; pc = np.einsum('nij,j->ni', R[QI], Tbc[:3, 3]) + p[QI]; pcam = np.einsum('nji,nj->ni', Rc, lm[LI] - pc)
            z = np.where(pcam[:, 2] > 0.05, pcam[:, 2], 1e9); pr = (pcam[:, :2] / z[:, None] - XY) * fxs / PXS
            r.append(pr.ravel())
            if VP > 0: r.append(((v - vb0[ks]) / VP).ravel())
            r.append(g_ / SG_BG * 0.0 + (g_ - bg) / SG_BG); r.append((a_ - ba) / SG_BA)
            if USEPRIOR:
                if prior is None:   # gauge: pose of first KF to the filter init
                    r.append(np.concatenate([logm(Rb0[ks[0]].T @ R[0]), p[0] - pb0[ks[0]]]) / np.array([0.003] * 3 + [0.01] * 3)); r.append((v[0] - vb0[ks[0]]) / 0.1)
                else:
                    pidx, xs, Lp = prior; dxs = []
                    for q in range(nk):
                        pass
                    pk = [kk - lo for kk in pidx]
                    d = []
                    for (kk, q) in zip(pidx, pk):
                        d.append(np.concatenate([logm(xs['R'][kk].T @ R[q]), p[q] - xs['p'][kk], v[q] - xs['v'][kk]]))
                    d.append(g_ - xs['bg']); d.append(a_ - xs['ba']); r.append(Lp.T @ np.concatenate(d))
            return np.concatenate(r)
        # sparsity
        nres = len(resf(x0)); S = np.zeros((nres, nx), bool); row = 0
        for q in range(nk - 1):
            S[row:row + 9, 9 * q:9 * q + 9] = 1; S[row:row + 9, 9 * (q + 1):9 * (q + 2)] = 1; S[row:row + 9, 9 * nk:9 * nk + 6] = 1; row += 9
        for l, m in enumerate(sel):
            for k, xy in m:
                q = k - lo; S[row:row + 2, 9 * q:9 * q + 6] = 1; S[row:row + 2, 9 * nk + 6 + 3 * l:9 * nk + 9 + 3 * l] = 1; row += 2
        if VP > 0:
            for q in range(nk): S[row:row + 3, 9 * q + 6:9 * q + 9] = 1; row += 3
        S[row:, :9 * nk + 6] = 1
        from scipy.sparse import csr_matrix
        sol = least_squares(resf, x0, jac_sparsity=csr_matrix(S), loss='huber', f_scale=3.0, x_scale='jac', max_nfev=10, method='trf')
        x = sol.x; R, p, v, g_, a_, lm = unpack(x)
        # write back
        for q, k in enumerate(ks): Rs[k] = R[q]; ps[k] = p[q]; vs[k] = v[q]
        bg, ba = g_.copy(), a_.copy()
        out_new[j] = (R[-1].copy(), p[-1].copy())
        if lo == 0 or True: out_old[lo] = (R[0].copy(), p[0].copy())
        # next window init: propagate newest KF from filter relative motion (keep filter-chain: new KF j+1 = smoothed j composed with filter relative)
        if j + 1 < n:
            for jj in range(j + 1, min(j + 1 + SLIDE, n)):
                Tf_prev = Rb0[j]; Rrel = Rb0[j].T @ Rb0[jj]; prel = Rb0[j].T @ (pb0[jj] - pb0[j])
                Rs[jj] = Rs[j] @ Rrel; ps[jj] = ps[j] + Rs[j] @ prel; vs[jj] = Rs[j] @ Rb0[j].T @ vb0[jj]
        # marginalization prior: Hessian of window (Schur out landmarks and the oldest KF)
        if USEPRIOR and j + 1 < n:
            J = sol.jac.toarray() if hasattr(sol.jac, 'toarray') else sol.jac
            # robust weights ignored; use J^T J
            H = J.T @ J; nk9 = 9 * nk + 6
            Hxx = H[:nk9, :nk9]; Hxl = H[:nk9, nk9:]; Hll = H[nk9:, nk9:]
            if nl:
                Hl = Hll.copy(); Hli = np.zeros_like(Hl)
                for l in range(nl): sl = slice(3 * l, 3 * l + 3); Hli[sl, sl] = np.linalg.inv(Hl[sl, sl] + 1e-9 * np.eye(3))
                Hs = Hxx - Hxl @ Hli @ Hxl.T
            else: Hs = Hxx
            keep = list(range(9, nk9)); Hm = Hs[np.ix_(keep, keep)] - Hs[np.ix_(keep, range(9))] @ np.linalg.inv(Hs[:9, :9] + 1e-6 * np.eye(9)) @ Hs[np.ix_(range(9), keep)]
            Hm = 0.5 * (Hm + Hm.T) + 1e-6 * np.eye(len(keep)); w, V = np.linalg.eigh(Hm); w = np.clip(w, 1e-8, None); Lp = V * np.sqrt(w)
            # the prior is on KFs lo+1..j and bias, expressed at solution values
            pidx = ks[1:]
            xs = {'R': {}, 'p': {}, 'v': {}, 'bg': bg.copy(), 'ba': ba.copy()}
            for q, k in enumerate(ks): xs['R'][k] = R[q].copy(); xs['p'][k] = p[q].copy(); xs['v'][k] = v[q].copy()
            prior = (pidx, xs, Lp)
        if (j // SLIDE) % 10 == 0: print("win", j, n, flush=True)
        j += SLIDE
    return out_new, out_old
def ate_rot(Rp, pp, ids):
    # camera pose in cam0 frame
    errs = []; yaw = []
    for i, (R, p) in zip(ids, zip(*pp)) if False else []: pass
res = {'name': name, 'M': M, 'prior': USEPRIOR, 'nkf': int(len(kfs))}
on, oo = run()
def evalp(P, tag):
    ids = sorted(P); fr = kfs[ids]
    Tm = []; 
    for i in ids:
        R, p = P[i]; Rc = R @ Tbc[:3, :3]; pc = R @ Tbc[:3, 3] + p; Tm.append((Rc, pc))
    pe = np.array([m[1] for m in Tm]); pg = GT[fr, :3, 3]; ex = np.linalg.norm(pe - pg, axis=1)
    rot = np.array([np.linalg.norm(logm(GT[f, :3, :3].T @ m[0])) for f, m in zip(fr, Tm)])
    res[tag] = dict(ate=float(np.sqrt((ex ** 2).mean())), mean=float(ex.mean()), end=float(ex[-1]), rot_mean_deg=float(np.degrees(rot).mean()), rot_end_deg=float(np.degrees(rot[-1])), n=len(ids))
    return ids
ids = evalp(on, 'smooth_newest'); evalp(oo, 'smooth_oldest')
ids = sorted(on); fr = kfs[ids]
pe = Test[fr, :3, 3]; ex = np.linalg.norm(pe - GT[fr, :3, 3], axis=1); rot = np.array([np.linalg.norm(logm(GT[f, :3, :3].T @ Test[f, :3, :3])) for f in fr])
res['ekf'] = dict(ate=float(np.sqrt((ex ** 2).mean())), mean=float(ex.mean()), end=float(ex[-1]), rot_mean_deg=float(np.degrees(rot).mean()), rot_end_deg=float(np.degrees(rot[-1])), n=len(ids))
json.dump(res, open(outf, 'w'))
