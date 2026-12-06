"""train.py STAGE(1|2) NAME STEPS DEV [flow_ckpt]"""
import sys, os, glob, math, time, numpy as np, torch, torch.nn.functional as Fn
from k1lib import *
stage, name, steps, dev = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), torch.device(sys.argv[4])
torch.manual_seed(0); rng = np.random.RandomState(0); np.random.seed(0)
files = [f for f in sorted(glob.glob(CK + os.environ.get('TRSPLIT', 'train') + '/*.npz')) if not f.endswith('.tmp.npz')]
if os.environ.get('MAXF'): files = files[:int(os.environ['MAXF'])]
FL = []
for f in files:
    d = np.load(f); fl = dict(G=torch.from_numpy(np.load(f[:-4] + '.G.npy')).to(dev), R=torch.from_numpy(d['R']).double().to(dev), p=torch.from_numpy(d['p']).double().to(dev),
        K=torch.from_numpy(d['K']).double().to(dev), pts=d['pts'], kid=d['kid'])
    P = torch.from_numpy(fl['pts']).double().to(dev); kt = torch.from_numpy(fl['kid']).long().to(dev); fl['P'] = P; fl['kt'] = kt
    fl['X'] = seed_world(fl, kt, P[:, :2], P[:, 2]); fl['ks'] = np.unique(fl['kid']); FL.append(fl)
print('flights', len(FL), flush=True)
def rotpred(K, Rrel, x):  # x (B,M,2) -> (B,M,2)
    xh = torch.cat([x.double(), torch.ones_like(x[..., :1]).double()], -1); d = torch.einsum('bij,bmj->bmi', K @ Rrel @ torch.linalg.inv(K), xh); return (d[..., :2] / d[..., 2:3]).float()
def inb(u, m=12): return (u[..., 0] > m) & (u[..., 0] < 319 - m) & (u[..., 1] > m) & (u[..., 1] < 239 - m)
def batch(B=16, M=24):
    out = dict(fr=[], uv0=[], xp=[], xg=[], Rrel=[], K=[], age=[])
    while len(out['fr']) < B:
        fl = FL[rng.randint(len(FL))]; N = fl['G'].shape[0]; k = int(rng.choice(fl['ks'])); s = int(math.exp(rng.uniform(0, math.log(150))))
        t = k + s
        if t >= N: continue
        m = torch.where(fl['kt'] == k)[0]
        if len(m) < 12: continue
        X = fl['X'][m]; gp, zp = gt_proj(fl, k, X, torch.full((len(m),), t - 1, device=dev)); gc, zc = gt_proj(fl, k, X, torch.full((len(m),), t, device=dev))
        ok = inb(gp) & inb(gc) & inb(fl['P'][m, :2]) & (zp > 0.3) & (zc > 0.3)
        if ok.sum() < 10: continue
        sel = torch.where(ok)[0]; sel = sel[torch.randint(len(sel), (M,), device=dev)]
        out['fr'].append(torch.stack([fl['G'][k], fl['G'][t - 1], fl['G'][t]])); out['uv0'].append(fl['P'][m[sel], :2].float()); out['xp'].append(gp[sel].float()); out['xg'].append(gc[sel].float())
        out['Rrel'].append(fl['R'][t].T @ fl['R'][t - 1]); out['K'].append(fl['K']); out['age'].append(float(s))
    o = {k_: torch.stack(v) if k_ != 'age' else torch.tensor(v, device=dev) for k_, v in out.items()}; return o
def blur_(x, sig):  # x (F,H,W) ; sig (F,)
    r = 9; a = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)[None]; k = torch.exp(-a * a / (2 * sig[:, None].clamp(min=0.2) ** 2)); k = k / k.sum(1, keepdim=True)
    k = torch.where(sig[:, None] < 0.3, (a == 0).float(), k); Fn_ = x.shape[0]; y = x[None]
    y = Fn.conv2d(Fn.pad(y, (r, r, 0, 0), mode='replicate'), k[:, None, None, :], groups=Fn_); return Fn.conv2d(Fn.pad(y, (0, 0, r, r), mode='replicate'), k[:, None, :, None], groups=Fn_)[0]
def augment(fr):  # (B,3,H,W) uint8 -> (3B,H,W) float
    B = fr.shape[0]; x = fr.float().div(255); g = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.6, 1.5); ga = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.7, 1.4); o = torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.1, 0.1)
    x = (x.clamp(1e-4, 1) ** ga) * g + o; x = x.reshape(B * 3, 240, 320)
    sig = torch.where(torch.rand(B * 3, device=dev) < 0.5, torch.empty(B * 3, device=dev).uniform_(0.5, 4.0), torch.zeros(B * 3, device=dev)); x = blur_(x, sig)
    return (x + 0.01 * torch.randn_like(x)).clamp(0, 1)
flow = Flow().to(dev)
if stage == 2:
    flow.load_state_dict(torch.load(sys.argv[5], map_location=dev)); flow.eval()
ref = Refiner().to(dev)
print('macs flow', flow.macs(), 'refiner/track', ref.macs(), flush=True)
net = flow if stage == 1 else ref
opt = torch.optim.Adam(net.parameters(), 2e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
def flow_prior(b, Gaug, B, grad=False):
    I = to_low(Gaug).reshape(B, 3, 48, 64); Hinv = lowH(b['K'][0].float(), b['Rrel'].float()) if False else torch.stack([lowH(b['K'][i].float(), b['Rrel'][i:i + 1].float())[0] for i in range(B)])
    Iw = derot_warp(I[:, 1:2], Hinv); return flow(I[:, 2:3], Iw)
t0 = time.time(); lsum = 0
for it in range(steps):
    b = batch(); B, M = b['uv0'].shape[:2]; Gaug = augment(b['fr'])
    xr = rotpred(b['K'], b['Rrel'], b['xp']); tgt = b['xg'] - xr
    if stage == 1:
        fl_ = flow_prior(b, Gaug, B); pr = flow_at(fl_, xr); loss = Fn.smooth_l1_loss(pr, tgt, beta=0.5); 
        if it % 200 == 0: print(it, float(loss), 'zero-prior err', float(tgt.norm(dim=-1).mean()), 'res', float((pr - tgt).norm(dim=-1).mean()), round(time.time() - t0), flush=True)
    else:
        with torch.no_grad():
            fl_ = flow_prior(b, Gaug, B)
            sg = torch.rand(B, 1, 1, device=dev) * 2.0 * torch.where(torch.rand(B, 1, 1, device=dev) < 0.25, 2.5, 1.0)
            xprev = b['xp'] + sg * torch.randn_like(b['xp']); xrn = rotpred(b['K'], b['Rrel'], xprev); fm = flow_at(fl_, xrn); xpred = xrn + fm
        Gs = Gaug.reshape(B * 3, 240, 320, 1); bi = torch.arange(B, device=dev).repeat_interleave(M)
        flat = lambda a: a.reshape(B * M, 2)
        age = b['age'][bi]; fmag = (xpred - xprev).reshape(B * M, 2).norm(dim=1)
        outs, xf = step_refine(ref, Gs, 3 * bi, flat(b['uv0']), 3 * bi + 1, flat(xprev), 3 * bi + 2, flat(xpred), age, fmag, 2)
        xg = flat(b['xg']); T1 = patch(Gs, 3 * bi, flat(b['uv0']), 4); T0 = patch(Gs, 3 * bi + 1, flat(xprev), 4); Cg = patch(Gs, 3 * bi + 2, xg, 4)
        ncc1 = (nrm(T1) * nrm(Cg)).sum((1, 2)); ncc0 = (nrm(T0) * nrm(Cg)).sum((1, 2)); vis = torch.maximum(ncc1, ncc0)
        reach = (xg - flat(xpred)).norm(dim=1) < 7.5; msk = ((vis > 0.4) & reach).float()
        loss = 0; lg = []
        for i, (xi, off, P, vl, _) in enumerate(outs):
            e = xg - (xi + off); nl, md = nll(P, e); hub = Fn.smooth_l1_loss(off, xg - xi, reduction='none', beta=0.5).sum(1)
            loss = loss + ((nl + 0.7 * hub) * msk).sum() / (msk.sum() + 1) * (1.0 if i else 0.5)
        efin = (xg - xf).norm(dim=1); lab = ((efin < 1.5) & (vis > 0.4)).float()
        bce = Fn.binary_cross_entropy_with_logits(outs[-1][3], lab); loss = loss + bce
        if it % 200 == 0:
            md = md.detach(); print(it, round(float(loss), 4), 'prior err', round(float((xg - flat(xpred)).norm(dim=1)[msk > 0].mean()), 3), 'final err', round(float(efin[msk > 0].mean()), 3), 'med', round(float(efin[msk > 0].median()), 3),
                  'md2', round(float(md[msk > 0].mean()), 2), 'val+', round(float(lab.mean()), 3), 'bce', round(float(bce), 3), round(time.time() - t0), flush=True)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
    if (it + 1) % 1000 == 0 or it == steps - 1: torch.save(net.state_dict(), f'ckpt_{name}.pt')
open(f'logs/train_{name}.done', 'w').write('1')
