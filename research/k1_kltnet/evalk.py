"""evalk.py MODE SPLITS OUT [dev]   MODE: base | k1 | k1nf (no stage-1 flow)   env: THR(valid prob), FLOWCK, REFCK, NS, MAXF, ITERS"""
import sys, os, glob, json, cv2, numpy as np, torch
from k1lib import *
mode, splits, out = sys.argv[1:4]; dev = torch.device(sys.argv[4] if len(sys.argv) > 4 else 'cuda:0')
NS = int(os.environ.get('NS', 1200)); RHO = 0.6; HMAX = 200; EG = float(os.environ.get('EGATE', 3.0)); THR = float(os.environ.get('THR', 0.5)); ITERS = int(os.environ.get('ITERS', 2))
if mode != 'base':
    ref = Refiner().to(dev); ref.load_state_dict(torch.load(os.environ.get('REFCK', 'ckpt_ref.pt'), map_location=dev)); ref.eval()
    if mode == 'k1': flow = Flow().to(dev); flow.load_state_dict(torch.load(os.environ.get('FLOWCK', 'ckpt_flow.pt'), map_location=dev)); flow.eval()
files = []
for sp in splits.split(','): files += sorted(glob.glob(CK + sp + '/*.npz'))
files = [f for f in files if not f.endswith('.tmp.npz')]
if os.environ.get('MAXF'): files = files[:int(os.environ['MAXF'])]
T_H = [20, 40, 100, 200]; rows = []; seeds = []; cal = {}; edl = []
BINS = [(1, 5), (6, 20), (21, 60), (61, 200)]
for f in files:
    fl = load_flight(f[:-4], dev); N = fl['G'].shape[0]; rng = np.random.RandomState(1)
    Gf = fl['G'].float().div(255).unsqueeze(-1)
    if mode == 'base': maps = Maps(Gf, 1, 0.0, 2)
    else:
        Gs = Gf
        if mode == 'k1':
            with torch.no_grad():
                Il = to_low(fl['G'].float().div(255)); Rr = torch.cat([torch.eye(3, device=dev, dtype=torch.double)[None], fl['R'][1:].transpose(1, 2) @ fl['R'][:-1]])
                Hinv = lowH(fl['K'], Rr).float(); Ilp = torch.cat([Il[:1], Il[:-1]]); flows = torch.cat([flow(Il[i:i + 64], derot_warp(Ilp[i:i + 64], Hinv[i:i + 64])) for i in range(0, N, 64)])
    pts = fl['pts']; kid = fl['kid']; m = kid + 40 < N; idx = np.where(m)[0]
    if len(idx) > NS: idx = np.sort(rng.choice(idx, NS, replace=False))
    uv0 = torch.from_numpy(pts[idx, :2]).double().to(dev); Z = torch.from_numpy(pts[idx, 2]).double().to(dev); k = torch.from_numpy(kid[idx]).long().to(dev)
    X = seed_world(fl, k, uv0, Z); n = len(idx)
    G8 = fl['G'].cpu().numpy(); sc_seed = np.array([cv2.cornerMinEigenVal(G8[kid[i]], 3)[int(round(pts[i, 1])), int(round(pts[i, 0]))] for i in idx])
    x = uv0.float().clone(); xprev = x.clone(); alive = torch.ones(n, dtype=torch.bool, device=dev); fov = torch.ones(n, dtype=torch.bool, device=dev)
    alive_until = torch.zeros(n, dtype=torch.long, device=dev); fov_until = torch.zeros(n, dtype=torch.long, device=dev); cause = torch.zeros(n, dtype=torch.long, device=dev)
    errs = torch.full((n, HMAX + 1), float('nan'), device=dev); Kd = fl['K']; Ki = torch.linalg.inv(Kd)
    for s in range(1, HMAX + 1):
        t = k + s; valid = (t < N) & (alive | fov)
        if not valid.any(): break
        ids = torch.where(valid)[0]; tt = t[ids].clamp(max=N - 1)
        guv, gz = gt_proj(fl, k[ids], X[ids], tt)
        infov = (gz > 0.3) & (guv[:, 0] > 8) & (guv[:, 0] < 311) & (guv[:, 1] > 8) & (guv[:, 1] < 231) & (t[ids] < N)
        fov[ids] = fov[ids] & infov; fov_until[ids[fov[ids]]] = s
        a = ids[alive[ids]]
        if len(a):
            ta = k[a] + s; Rrel = fl['R'][ta].transpose(1, 2) @ fl['R'][ta - 1]
            xh = torch.cat([x[a].double(), torch.ones(len(a), 1, device=dev, dtype=torch.double)], 1)
            d2 = torch.einsum('nij,nj->ni', Kd @ Rrel @ Ki, xh); pred = (d2[:, :2] / d2[:, 2:3]).float()
            if mode == 'base':
                q, ok, rel = klt(maps, ta - 1, x[a], maps, ta, pred); ok &= rel < RHO; sig = None
            else:
                with torch.no_grad():
                    fm = torch.zeros(len(a), device=dev)
                    if mode == 'k1': pred = pred + flow_at(flows[ta], pred[:, None])[:, 0]; fm = (pred - x[a]).norm(dim=1)
                    outs, q = step_refine(ref, Gs, k[a], uv0[a].float(), ta - 1, x[a], ta, pred, torch.full((len(a),), float(s), device=dev), fm, ITERS)
                    pv = torch.sigmoid(outs[-1][3]); ok = pv > THR; P = outs[-1][2]
            ok &= (q[:, 0] > 8) & (q[:, 0] < 311) & (q[:, 1] > 8) & (q[:, 1] < 231)
            gu, gzz = gt_proj(fl, k[a], X[a], ta); e = (q.double() - gu).norm(dim=1); okE = e < EG
            if mode != 'base':
                nl, md = nll(P, (gu.float() - q)); sigeq = torch.exp(-(P[:, 0] + P[:, 1]) / 2)
                for bi, (lo, hi) in enumerate(BINS):
                    if lo <= s <= hi:
                        sel = okE & ok; c = cal.setdefault(bi, dict(n=0, md=0., cov=0, sg=0., nn=0, md_all=0.)); c['n'] += int(sel.sum()); c['md'] += float(md[sel].sum()); c['cov'] += int((md[sel] < 5.991).sum()); c['sg'] += float(sigeq[sel].sum()); c['nn'] += 1
            if mode != 'base':
                ed = ok & ~okE
                if ed.any(): edl.append(torch.stack([torch.full((int(ed.sum()),), float(s), device=dev), pv[ed], outs[-1][4][ed][:, 0].flatten(1).amax(1), outs[-1][4][ed][:, 1].flatten(1).amax(1), e[ed].float(), sigeq[ed]], 1).cpu().numpy())
            c_ = torch.where(~ok, 1, torch.where(~okE, 2, 0)); newdead = (c_ > 0); cause[a[newdead]] = c_[newdead] ; ok &= okE
            alive[a] = ok; xprev[a] = x[a]; x[a] = torch.where(ok[:, None], q, x[a]); aa = a[ok]; alive_until[aa] = s; errs[aa, s] = e[ok].float()
    au = alive_until.cpu().numpy(); fu = fov_until.cpu().numpy(); E = errs.cpu().numpy(); cs = cause.cpu().numpy()
    for T in T_H:
        den = (fu >= T) & ((kid[idx] + T) < N); num = den & (au >= T)
        rows.append(dict(f=fl['name'], T=T, den=int(den.sum()), num=int(num.sum()), err=E[num, T].tolist()[:400]))
    seeds.append(np.stack([sc_seed, au, fu, cs, kid[idx]], 1).astype(np.float32)); seeds[-1] = np.concatenate([np.full((len(idx), 1), len(seeds)), seeds[-1]], 1)
    del fl; torch.cuda.empty_cache()
json.dump(dict(rows=rows, cal=cal, mode=mode, thr=THR), open(out + '.surv.json', 'w')); np.save(out + '.edeath.npy', np.concatenate(edl) if edl else np.zeros((0, 6))); np.save(out + '.seeds.npy', np.concatenate(seeds)); open(out + '.done', 'w').write('1')
