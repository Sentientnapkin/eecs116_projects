"""evalv0.py MODE CKPT SPLITS OUT [dev] : track survival + reacquisition, GT-reprojection. MODE in I320,I160,EMB."""
import sys, os, glob, json, numpy as np, torch
from e2lib import *
mode, ck, splits, out = sys.argv[1:5]; dev = torch.device(sys.argv[5] if len(sys.argv) > 5 else 'cuda:0')
NS = int(os.environ.get('NS', 1200)); NQ = int(os.environ.get('NQ', 300)); RHO = float(os.environ.get('RHO', 0.6)); HMAX = 200
enc = None
if mode == 'EMB':
    sd = torch.load(ck, map_location='cpu'); enc = mkenc(sd['c1'], sd['c2']).to(dev); enc.load_state_dict(sd['sd']); enc.eval()
files = []
for sp in splits.split(','): files += sorted(glob.glob(C + sp + '/*.npz'))
files = [f for f in files if not f.endswith('.tmp.npz')]
if os.environ.get('MAXF'): files = files[:int(os.environ['MAXF'])]
T_H = [20, 40, 100, 200]; RH = [10, 20, 40, 100]
rows = []; rq = []
for f in files:
    fl = load_flight(f[:-4], dev); N = fl['G'].shape[0]; rng = np.random.RandomState(1)
    maps = build_maps(fl, mode, enc)
    pts = fl['pts']; kid = fl['kid']; m = kid + 40 < N; idx = np.where(m)[0]
    if len(idx) > NS: idx = np.sort(rng.choice(idx, NS, replace=False))
    uv0 = torch.from_numpy(pts[idx, :2]).double().to(dev); Z = torch.from_numpy(pts[idx, 2]).double().to(dev); k = torch.from_numpy(kid[idx]).long().to(dev)
    X = seed_world(fl, k, uv0, Z); n = len(idx)
    x = uv0.float().clone(); alive = torch.ones(n, dtype=torch.bool, device=dev); fov = torch.ones(n, dtype=torch.bool, device=dev)
    alive_until = torch.zeros(n, dtype=torch.long, device=dev); fov_until = torch.zeros(n, dtype=torch.long, device=dev)
    errs = torch.full((n, HMAX + 1), float('nan'), device=dev); Kd = fl['K']; Ki = torch.linalg.inv(Kd)
    for s in range(1, HMAX + 1):
        t = k + s; valid = (t < N) & (alive | fov)
        if not valid.any(): break
        ids = torch.where(valid)[0]; tt = t[ids].clamp(max=N - 1)
        # gt
        guv, gz = gt_proj(fl, k[ids], X[ids], tt)
        infov = (gz > 0.3) & (guv[:, 0] > 8) & (guv[:, 0] < 311) & (guv[:, 1] > 8) & (guv[:, 1] < 231) & (t[ids] < N)
        fov[ids] = fov[ids] & infov; fov_until[ids[fov[ids]]] = s
        a = ids[alive[ids]]
        if len(a):
            ta = (k[a] + s)
            Rrel = fl['R'][ta].transpose(1, 2) @ fl['R'][ta - 1]
            xh = torch.cat([x[a].double(), torch.ones(len(a), 1, device=dev, dtype=torch.double)], 1)
            d2 = torch.einsum('nij,nj->ni', Kd @ Rrel @ Ki, xh); pred = (d2[:, :2] / d2[:, 2:3]).float()
            q, ok, rel = klt(maps, ta - 1, x[a], maps, ta, pred)
            ok &= rel < RHO; ok &= (q[:, 0] > 8) & (q[:, 0] < 311) & (q[:, 1] > 8) & (q[:, 1] < 231)
            gu, gzz = gt_proj(fl, k[a], X[a], ta); e = (q.double() - gu).norm(dim=1)
            ok &= e < 3.0
            alive[a] = ok; x[a] = torch.where(ok[:, None], q, x[a]); aa = a[ok]; alive_until[aa] = s; errs[aa, s] = e[ok].float()
    au = alive_until.cpu().numpy(); fu = fov_until.cpu().numpy(); E = errs.cpu().numpy()
    for T in T_H:
        den = (fu >= T) & ((kid[idx] + T) < N); num = den & (au >= T)
        rows.append(dict(f=fl['name'], T=T, den=int(den.sum()), num=int(num.sum()), err=E[num, T].tolist()[:400]))
    # reacquisition
    sel = rng.choice(n, min(NQ, n), replace=False); sel_t = torch.from_numpy(sel).long().to(dev)
    for h in RH:
        okq = sel_t[(fov_until[sel_t] >= h) & ((k[sel_t] + h) < N)]
        if len(okq) == 0: continue
        th = k[okq] + h; guv, _ = gt_proj(fl, k[okq], X[okq], th)
        ang = torch.rand(len(okq), device=dev) * 6.2832; rad = 6 * torch.sqrt(torch.rand(len(okq), device=dev))
        cen = guv.float() + torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], 1)
        s0 = maps.sl[0]; R = int(round(12 / s0)); r = 4
        nat = lambda p: maps.fr(p, 0)
        c0 = torch.round(nat(cen)); c0 = c0.clamp(r + R + 1, None)
        o = offs(r, dev); ar = torch.arange(-R, R + 1, device=dev, dtype=torch.float32); yy, xx = torch.meshgrid(ar, ar, indexing='ij'); cand = torch.stack([xx, yy], -1).reshape(1, -1, 2)
        for c in range(0, len(okq), 50):
            qi = okq[c:c + 50]; b = len(qi)
            T0 = samp(maps.M[0], k[qi], nat(uv0[qi].float())[:, None] + o).reshape(b, -1); T0 = T0 - T0.mean(1, keepdim=True); T0 = T0 / (T0.norm(dim=1, keepdim=True) + 1e-6)
            cc = c0[c:c + 50]; pos = (cc[:, None, :] + cand)  # b,nc,2
            D = samp(maps.M[0], th[c:c + 50], (pos[:, :, None, :] + o[None]).reshape(b, -1, 2)).reshape(b, pos.shape[1], -1)
            D = D - D.mean(2, keepdim=True); D = D / (D.norm(dim=2, keepdim=True) + 1e-6)
            sc = torch.einsum('bkd,bd->bk', D, T0)
            s1, i1 = sc.max(1); p1 = pos[torch.arange(b), i1]  # native coords
            far = ((pos - p1[:, None]).norm(dim=2) * s0) > 3.0; s2 = torch.where(far, sc, torch.full_like(sc, -2)).max(1)[0]
            q320 = maps.to(p1, 0)
            q2, ok2, rel2 = klt(maps, k[qi], uv0[qi].float(), maps, th[c:c + 50], q320, iters=5)
            g = guv[c:c + 50].double()
            rq.append(np.stack([np.full(b, h), s1.cpu().numpy(), s2.cpu().numpy(), (q320.double() - g).norm(dim=1).cpu().numpy(), np.where(ok2.cpu().numpy(), (q2.double() - g).norm(dim=1).cpu().numpy(), 99.), rel2.cpu().numpy()], 1))
    del fl, maps; torch.cuda.empty_cache()
json.dump(rows, open(out + '.surv.json', 'w')); np.save(out + '.reacq.npy', np.concatenate(rq))
open(out + '.done', 'w').write('1')
