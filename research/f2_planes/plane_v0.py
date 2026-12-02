"""v0: online-causal wall/floor plane fit on filter triangulated points; depth/plane error vs GT-triangulated reference."""
import sys, json, struct, zipfile, glob, math, numpy as np
from pathlib import Path
H = Path('/data/backups/rganapa/Sebastian/eecs116_projects/research'); W = H / 'f2_planes'
tab = open(H / 'paradigm_diag/stage1/data/or_tab.bin', 'rb').read(); nfl = struct.unpack('i', tab[:4])[0]
ids = [f['id'] for f in json.load(open(H / 'paradigm_diag/stage1/data/or_meta.json'))['flights']]
THR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05; ASG = float(sys.argv[2]) if len(sys.argv) > 2 else 0.08; DD = sys.argv[3] if len(sys.argv) > 3 else 'data2'
def q2m(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def gt_frames(i):
    n, off = struct.unpack('ii', tab[4+32*i+24:4+32*i+32]); hdr = 4 + 32*nfl
    return np.frombuffer(tab, np.float32, n*16, hdr + 4*off).reshape(n, 16).astype(float)
rng = np.random.RandomState(1)
def detect(P, nwall=4):
    """P (N,3) filter-frame points, z up. returns list of planes (n(3), d, kind)"""
    planes = []
    if len(P) < 40: return planes
    # floor/ceiling: z peaks
    z = P[:, 2]; hist, ed = np.histogram(z, bins=np.arange(z.min(), z.max()+0.05, 0.05)) if z.max()-z.min() > 0.1 else (np.array([len(z)]), [z.min(), z.max()])
    for _ in range(2):
        b = np.argmax(hist)
        if hist[b] < 25: break
        zc = np.median(z[np.abs(z-(ed[b]+0.025)) < THR]); planes.append((np.array([0, 0, 1.0]), zc, 'h'))
        hist[max(0, b-3):b+4] = 0
    rem = np.ones(len(P), bool); xy = P[:, :2]
    for _ in range(nwall):
        idx = np.where(rem)[0]
        if len(idx) < 25: break
        best = None
        for _ in range(150):
            a, b = rng.choice(idx, 2, replace=False); d = xy[b]-xy[a]; L = np.linalg.norm(d)
            if L < 0.6: continue
            n2 = np.array([-d[1], d[0]])/L; off = n2 @ xy[a]
            inl = idx[np.abs(xy[idx] @ n2 - off) < THR]
            if best is None or len(inl) > len(best[0]): best = (inl, n2)
        if best is None or len(best[0]) < 25: break
        inl, n2 = best
        for _ in range(2):  # LS refine (total least squares on xy)
            c = xy[inl].mean(0); u, s, vt = np.linalg.svd(xy[inl]-c, full_matrices=False); n2 = vt[1]; off = n2 @ c
            inl = idx[np.abs(xy[idx] @ n2 - off) < THR]
        ext = np.ptp(xy[inl] @ vt[0]) if len(inl) > 3 else 0
        if len(inl) < 25 or ext < 1.0: break
        planes.append((np.array([n2[0], n2[1], 0.0]), off, 'w')); rem[inl] = False
    return planes
rows = []; AL = []
for rf in sorted(glob.glob(str(W / DD / '*.rvd'))):
    fid = Path(rf).stem; G = gt_frames(ids.index(fid))
    ep = json.loads(zipfile.ZipFile(H / f'final_accum/pools/val90/{fid}.zip').read(f'{fid}/episode.json'))['config']
    Tic = np.linalg.inv(np.array(ep['imu']['T_cam_imu']).reshape(4, 4)); Rbc = Tic[:3, :3]; pbc = Tic[:3, 3]
    CL = {}; FT = []
    for ln in open(rf):
        t = ln.split()
        if t[1] == 'CL':
            v = np.array(t[3:], float); CL[int(t[2])] = (v[:3], v[3:12].reshape(3, 3))
        elif t[1] == '' or t[0] == 'RVD2':
            n = int(t[5]); a = 6; ob = []
            if len(t) < 6+3*n: continue
            for _ in range(n): ob.append((int(t[a]), float(t[a+1]), float(t[a+2]))); a += 3
            FT.append((int(t[1]), np.array(t[2:5], float), ob))
    def gcam(k):
        f = G[min(k, len(G)-1)]; Rg = q2m(f[3:7]); return Rg @ Rbc, f[:3] + Rg @ pbc
    def fcam(k):
        p, R = CL[k]; return R @ Rbc, p + R @ pbc
    buf = []; planes = []; last_det = -999; st = dict(n=0, gt=0, asg=0, e0=[], e1=[], n0=[], n1=[], pl=0)
    for (kf, pf, ob) in sorted(FT, key=lambda x: x[0]):
        if kf - last_det >= 30:
            planes = detect(np.array(buf[-500:])) if buf else []; last_det = kf; st['pl'] += len(planes)
        buf.append(pf)
        if len(ob) < 4 or any(o[0] not in CL for o in ob): continue
        st['n'] += 1
        # GT triangulation
        A = np.zeros((3, 3)); b = np.zeros(3); cs = []; ds = []
        for k, x, y in ob:
            Rg, c = gcam(k); d = Rg @ np.array([x, y, 1.0]); d /= np.linalg.norm(d); M = np.eye(3)-np.outer(d, d); A += M; b += M @ c; cs.append(c); ds.append(d)
        try: Xg = np.linalg.solve(A, b)
        except Exception: continue
        res = [np.linalg.norm((np.eye(3)-np.outer(d, d)) @ (Xg-c))/max(1e-6, np.linalg.norm(Xg-c)) for c, d in zip(cs, ds)]
        ang = max(math.degrees(math.acos(np.clip(d1 @ d2, -1, 1))) for d1 in ds for d2 in (ds[0], ds[-1]))
        if np.sqrt(np.mean(np.square(res)))*ep['camera']['fx'] > 1.0 or ang < 3: continue
        # local alignment filter->GT from obs clones
        Ms = sum(gcam(k)[0] @ fcam(k)[0].T for k, _, _ in ob); u, s, vt = np.linalg.svd(Ms); Ra = u @ vt
        ta = np.mean([gcam(k)[1] - Ra @ fcam(k)[1] for k, _, _ in ob], 0)
        st['gt'] += 1
        # assignment to the most recently detected planes
        bd = None
        for n_, d_, kind in planes:
            dist = n_ @ pf - d_
            if abs(dist) < ASG and (bd is None or abs(dist) < abs(bd[0])): bd = (dist, n_, kind)
        if bd is None: continue
        st['asg'] += 1; dist, n_, kind = bd; pp = pf - dist*n_
        e0 = Ra @ pf + ta - Xg; e1 = Ra @ pp + ta - Xg
        # depth error along first-camera ray (GT frame)
        c0 = gcam(ob[0][0])[1]; ray = (Xg-c0)/np.linalg.norm(Xg-c0)
        st['e0'].append(abs(e0 @ ray)); st['e1'].append(abs(e1 @ ray)); st['n0'].append(np.linalg.norm(e0)); st['n1'].append(np.linalg.norm(e1))
    rows.append(dict(id=fid, tri=st['n'], gt=st['gt'], asg=st['asg'], planes=st['pl'], d0=float(np.median(st['e0'])) if st['e0'] else None, d1=float(np.median(st['e1'])) if st['e1'] else None, p0=float(np.median(st['n0'])) if st['n0'] else None, p1=float(np.median(st['n1'])) if st['n1'] else None, m0=float(np.mean(st['n0'])) if st['n0'] else None, m1=float(np.mean(st['n1'])) if st['n1'] else None))
    print(rows[-1], flush=True)
json.dump(rows, open(W / f'res/plane_v0_{THR}_{ASG}.json', 'w'))
tot = sum(r['gt'] for r in rows); asg = sum(r['asg'] for r in rows)
def wm(k): return sum(r[k]*r['asg'] for r in rows if r[k] is not None)/max(1, sum(r['asg'] for r in rows if r[k] is not None))
print('TOTAL gt-ok pts', tot, 'assigned frac %.3f' % (asg/tot), 'depth err med(per-flight, wtd) before %.3f after %.3f' % (wm('d0'), wm('d1')), '3D med before %.3f after %.3f  mean before %.3f after %.3f' % (wm('p0'), wm('p1'), wm('m0'), wm('m1')))
