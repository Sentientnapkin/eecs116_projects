"""reloc_offline.py [steer=0/1] : offline relocaliser accuracy test on val90 room flights, using ONLY the filter's own dumped
keyframe poses + triangulated KLT points (data/*.rvd, from run_dump.sh); GT used only to score. Writes res/reloc_<tag>.json (per-query rows)."""
import sys, json, struct, zipfile, glob, math, numpy as np, cv2
from pathlib import Path
H = Path('/data/backups/rganapa/Sebastian/eecs116_projects/research'); W = H / 'f2_planes'
STEER = int(sys.argv[1]) if len(sys.argv) > 1 else 0; TAG = sys.argv[2] if len(sys.argv) > 2 else f'st{STEER}'
NPT = int(sys.argv[3]) if len(sys.argv) > 3 else 200       # FAST query keypoints kept
tab = open(H / 'paradigm_diag/stage1/data/or_tab.bin', 'rb').read(); nfl = struct.unpack('i', tab[:4])[0]
meta = json.load(open(H / 'paradigm_diag/stage1/data/or_meta.json'))['flights']; ids = [f['id'] for f in meta]
def q2m(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def gt_frames(i):
    n, off = struct.unpack('ii', tab[4+32*i+24:4+32*i+32]); hdr = 4 + 32*nfl
    return np.frombuffer(tab, np.float32, n*16, hdr + 4*off).reshape(n, 16).astype(float)
rng = np.random.RandomState(0); PS = 15
PAIRS = np.clip(np.round(rng.normal(0, PS/2.5, (256, 4))), -PS, PS)
def desc(img, pts, steer):
    out = []; keep = []
    for n, (u, v) in enumerate(pts):
        u0, v0 = int(round(u)), int(round(v))
        if u0 < 22 or v0 < 22 or u0 >= img.shape[1]-22 or v0 >= img.shape[0]-22: continue
        P = PAIRS
        if steer:
            r = 15; patch = img[v0-r:v0+r+1, u0-r:u0+r+1].astype(float); yy, xx = np.mgrid[-r:r+1, -r:r+1]
            th = math.atan2((patch*yy).sum(), (patch*xx).sum()); c, s = math.cos(th), math.sin(th)
            P = np.stack([c*PAIRS[:, 0]-s*PAIRS[:, 1], s*PAIRS[:, 0]+c*PAIRS[:, 1], c*PAIRS[:, 2]-s*PAIRS[:, 3], s*PAIRS[:, 2]+c*PAIRS[:, 3]], 1)
            P = np.round(P).astype(int)
        else: P = PAIRS.astype(int)
        a = img[v0+P[:, 1], u0+P[:, 0]]; b = img[v0+P[:, 3], u0+P[:, 2]]
        out.append(np.packbits(a < b)); keep.append(n)
    return (np.array(out) if out else np.zeros((0, 32), np.uint8)), keep
POP = np.array([bin(i).count('1') for i in range(256)], np.uint8)
def ham(A, B): return POP[A[:, None, :] ^ B[None, :, :]].sum(-1)
fast = cv2.FastFeatureDetector_create(threshold=int(__import__("os").environ.get("FT","20")), nonmaxSuppression=True)
def load_img(z, name):
    g = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (320, 240), interpolation=cv2.INTER_AREA); return cv2.GaussianBlur(g, (5, 5), 1.5)
def rotang(R): return math.degrees(math.acos(max(-1, min(1, (np.trace(R)-1)/2))))
rows = []; KFN = []
for rf in sorted(glob.glob(str(W / 'data/*.rvd'))):
    fid = Path(rf).stem; gi = ids.index(fid); G = gt_frames(gi)
    ep = json.loads(zipfile.ZipFile(H / f'final_accum/pools/val90/{fid}.zip').read(f'{fid}/episode.json'))['config']
    cam = ep['camera']; fx = cam['fx']; cx = cam['cx']; cy = cam['cy']
    Tci = np.array(ep['imu']['T_cam_imu']).reshape(4, 4); Tic = np.linalg.inv(Tci); Rbc = Tic[:3, :3]; pbc = Tic[:3, 3]
    CL = {}; FT = []
    for ln in open(rf):
        t = ln.split()
        if t[1] == 'CL':
            k = int(t[2]); v = np.array(t[3:], float); CL[k] = dict(p=v[:3], R=v[3:12].reshape(3, 3), vp=v[12:15], vt=v[15:18])
        else:
            pf = np.array(t[2:5], float); n = int(t[5]); a = 6
            for _ in range(n):
                fr = int(t[a]); v = np.array(t[a+1:a+15], float); FT.append((fr, pf, v[:2], v[2:11].reshape(3, 3), v[11:14])); a += 15
    def gtcam(k):
        f = G[min(k, len(G)-1)]; Rg = q2m(f[3:7]); return Rg @ Rbc, f[:3] + Rg @ pbc
    z = zipfile.ZipFile(H / f'final_accum/pools/val90/{fid}.zip'); names = sorted([n for n in z.namelist() if n.endswith('.png')], key=lambda s: int(Path(s).stem))
    KF = {}
    for fr, pf, xy, Rwc, pwc in FT:
        KF.setdefault(fr, []).append((Rwc.T @ (pf - pwc), xy))
    kfs = sorted(k for k in KF if k in CL)
    imgs = {}; MAP = {}
    for k in kfs:
        img = load_img(z, names[k]); imgs[k] = img
        pts = np.array([[(fx*xy[0]+cx)/2, (fx*xy[1]+cy)/2] for _, xy in KF[k]])
        d, keep = desc(img, pts, STEER); MAP[k] = (d, np.array([KF[k][i][0] for i in keep]).reshape(-1, 3))
    KFN.extend(len(MAP[k][0]) for k in kfs)
    for q in kfs:
        if q < 200: continue
        Rq, pq = gtcam(q)
        true = []
        for j in kfs:
            if j > q-200: continue
            Rj, pj = gtcam(j); dist = np.linalg.norm(pq-pj); ang = rotang(Rj.T @ Rq)
            fw = Rq[:, 2] @ Rj[:, 2]
            if dist < 1.0 and fw > math.cos(math.radians(45)): true.append(j)
        cq = CL[q]; cands = []
        for j in kfs:
            if j > q-200 or len(MAP[j][0]) < 8: continue
            cj = CL[j]; d = np.linalg.norm(cq['p']-cj['p']); sig = math.sqrt(cq['vp'].mean()+cj['vp'].mean())
            fwq = (cq['R'] @ Rbc)[:, 2]; fwj = (cj['R'] @ Rbc)[:, 2]
            if d < 1.0 + 3*sig and fwq @ fwj > math.cos(math.radians(45)): cands.append((d, j))
        cands.sort(); cands = [j for _, j in cands[:4]]
        row = dict(id=fid, q=q, true=true, cands=cands, best=None)
        if cands:
            img = imgs[q]; kp = fast.detect(img, None); kp = sorted(kp, key=lambda p: -p.response)[:NPT]
            pts = np.array([p.pt for p in kp]).reshape(-1, 2); dq, keep = desc(img, pts, STEER); pts = pts[keep]
            nq = np.array([[(2*u+0.5-cx)/fx, (2*v+0.5-cy)/fx] for u, v in pts]).reshape(-1, 2)
            row['nq'] = len(dq); res = []
            for j in cands:
                dj, Xj = MAP[j]
                if len(dq) < 8: continue
                Hm = ham(dq, dj); o = np.argsort(Hm, 1); b1 = Hm[np.arange(len(dq)), o[:, 0]]; b2 = Hm[np.arange(len(dq)), o[:, 1]] if dj.shape[0] > 1 else np.full(len(dq), 256)
                ok = (b1 < 0.8*b2) & (b1 < 80); qi = np.where(ok)[0]
                if len(qi) < 6: res.append(dict(j=j, nm=int(len(qi)), ninl=0)); continue
                obj = Xj[o[qi, 0]].astype(np.float64); img_p = nq[qi].astype(np.float64)
                try:
                    suc, rv, tv, inl = cv2.solvePnPRansac(obj, img_p, np.eye(3), None, iterationsCount=100, reprojectionError=3.0/fx, confidence=0.99, flags=cv2.SOLVEPNP_AP3P)
                except cv2.error: suc = False
                if not suc or inl is None or len(inl) < 5: res.append(dict(j=j, nm=int(len(qi)), ninl=0)); continue
                inl = inl.ravel(); rv, tv = cv2.solvePnPRefineLM(obj[inl], img_p[inl], np.eye(3), None, rv, tv)
                Rm = cv2.Rodrigues(rv)[0]; # X_q = Rm X_j + t  (both camera frames)
                tc = -Rm.T @ tv.ravel()   # query camera position in keyframe-j camera frame
                Rj, pj = gtcam(j); Rgt = Rj.T @ Rq; tgt = Rj.T @ (pq-pj)
                proj, Jc = cv2.projectPoints(obj[inl], rv, tv, np.eye(3), None); J = Jc[:, :6]
                try: cov = np.linalg.inv(J.T @ J) * (1.0/fx)**2; sg = math.sqrt(np.trace(cov[3:, 3:]))
                except Exception: sg = float('nan')
                res.append(dict(j=j, nm=int(len(qi)), ninl=int(len(inl)), terr=float(np.linalg.norm(tc-tgt)), rerr=rotang(Rm.T @ Rgt) if False else rotang(Rgt.T @ Rm.T), sig_t=sg, gtdist=float(np.linalg.norm(pq-pj)), jtrue=j in true, fw=float(math.degrees(math.acos(max(-1, min(1, Rq[:, 2] @ Rj[:, 2])))))))
            if res: row['best'] = max(res, key=lambda r: r['ninl']); row['all'] = res
        rows.append(row)
    print(fid, len(kfs), len([r for r in rows if r['id'] == fid]), flush=True)
json.dump(rows, open(W / f'res/reloc_{TAG}.json', 'w'))

print('pts/kf mean %.1f median %.1f nkf %d'%(np.mean(KFN),np.median(KFN),len(KFN)))
