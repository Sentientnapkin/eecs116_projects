"""KLT front-end: continuous LK tracks (forward-backward checked), exposed as pairwise matches between any two frames."""
import numpy as np, cv2, os; cv2.setNumThreads(1)
from common import *
CACHE = H2 + 'cache/klt/'

class KLT:
    name = 'klt'
    def __init__(s, max_pts=300, min_pts=200): s.max_pts, s.min_pts, s.tr = max_pts, min_pts, {}
    def _tracks(s, fl):
        if fl.id in s.tr: return s.tr[fl.id]
        os.makedirs(CACHE, exist_ok=True); fn = CACHE + fl.id + '_v2.npz'
        if os.path.exists(fn):
            z = np.load(fn); s.tr[fl.id] = (z['ids'], z['pts'], z['off']); return s.tr[fl.id]
        T = fl.n; nid = 0; ids = np.zeros(0, np.int64); pts = np.zeros((0, 2), np.float32)
        I, Pp, off = [], [], [0]
        prev = None; lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        for t in range(T):
            im = fl.img(t)
            if prev is not None and len(pts):
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, im, pts.reshape(-1, 1, 2), None, **lk)
                p0, st2, _ = cv2.calcOpticalFlowPyrLK(im, prev, p1, None, **lk)
                ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p0[:, 0] - pts, axis=1) < 1.0)
                p1 = p1[:, 0]; h, w = im.shape; ok &= (p1[:, 0] > 2) & (p1[:, 0] < w - 3) & (p1[:, 1] > 2) & (p1[:, 1] < h - 3)
                pts, ids = p1[ok], ids[ok]
            if len(pts) < s.min_pts:
                mask = np.full(im.shape, 255, np.uint8)
                for q in pts: cv2.circle(mask, (int(q[0]), int(q[1])), 12, 0, -1)
                nw = cv2.goodFeaturesToTrack(im, s.max_pts - len(pts), 0.01, 12, mask=mask)
                if nw is not None:
                    nw = nw[:, 0].astype(np.float32); k = len(nw)
                    ids = np.concatenate([ids, np.arange(nid, nid + k)]); pts = np.vstack([pts, nw]); nid += k
            I.append(ids.copy()); Pp.append(pts.copy()); off.append(off[-1] + len(ids)); prev = im
        r = (np.concatenate(I), np.concatenate(Pp), np.array(off)); np.savez(fn, ids=r[0], pts=r[1], off=r[2]); s.tr[fl.id] = r; return r
    def matches(s, fl, fa, fb):
        ids, pts, off = s._tracks(fl)
        ia, pa = ids[off[fa]:off[fa + 1]], pts[off[fa]:off[fa + 1]]; ib, pb = ids[off[fb]:off[fb + 1]], pts[off[fb]:off[fb + 1]]
        c, xa, xb = np.intersect1d(ia, ib, return_indices=True)
        if len(c) == 0: return None
        return pa[xa].astype(float), pb[xb].astype(float), np.ones(len(c))
