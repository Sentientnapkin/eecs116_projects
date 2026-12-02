"""KLT front-end: continuous LK tracks (forward-backward checked), exposed as pairwise matches between any two frames."""
import numpy as np, cv2, os; cv2.setNumThreads(1)
from common import *
CACHE = H2 + 'cache/klt/'

class KLT:
    name = 'klt'
    def __init__(s, max_pts=300, min_pts=200): s.max_pts, s.min_pts, s.tr = max_pts, min_pts, {}
    def _tracks(s, fl):
        if fl.id in s.tr: return s.tr[fl.id]
        os.makedirs(CACHE, exist_ok=True); fn = CACHE + fl.id + '.npy'
        if os.path.exists(fn): s.tr[fl.id] = np.load(fn); return s.tr[fl.id]
        T = fl.n; pos = np.full((T, 4000, 2), np.nan, np.float32); nid = 0; ids = np.zeros(0, int); pts = np.zeros((0, 2), np.float32)
        prev = None; lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        for t in range(T):
            im = fl.img(t)
            if prev is not None and len(pts):
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, im, pts.reshape(-1, 1, 2), None, **lk)
                p0, st2, _ = cv2.calcOpticalFlowPyrLK(im, prev, p1, None, **lk)
                ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p0[:, 0] - pts, axis=1) < 1.0)
                p1 = p1[:, 0]; h, w = im.shape; ok &= (p1[:, 0] > 2) & (p1[:, 0] < w - 3) & (p1[:, 1] > 2) & (p1[:, 1] < h - 3)
                pts, ids = p1[ok], ids[ok]
            if len(pts) < s.min_pts and nid < 3900:
                mask = np.full(im.shape, 255, np.uint8)
                for q in pts: cv2.circle(mask, (int(q[0]), int(q[1])), 12, 0, -1)
                nw = cv2.goodFeaturesToTrack(im, s.max_pts - len(pts), 0.01, 12, mask=mask)
                if nw is not None:
                    nw = nw[:, 0].astype(np.float32); k = min(len(nw), 3999 - nid)
                    ids = np.concatenate([ids, np.arange(nid, nid + k)]); pts = np.vstack([pts, nw[:k]]); nid += k
            pos[t, ids] = pts; prev = im
        pos = pos[:, :max(nid, 1)]; np.save(fn, pos); s.tr[fl.id] = pos; return pos
    def matches(s, fl, fa, fb):
        pos = s._tracks(fl); a, b = pos[fa], pos[fb]; ok = ~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0])
        if ok.sum() == 0: return None
        return a[ok].astype(float), b[ok].astype(float), np.ones(ok.sum())
