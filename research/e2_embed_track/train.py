"""train.py NAME c1 c2 STEPS DEV [pos_w] : contrastive/correspondence training on train-split flights (GT poses + triangulated landmarks)."""
import sys, os, glob, math, time, numpy as np, torch, torch.nn.functional as Fn
from e2lib import *
name, c1, c2, steps, dev = sys.argv[1], int(sys.argv[1 + 1]), int(sys.argv[3]), int(sys.argv[4]), torch.device(sys.argv[5])
torch.manual_seed(0); rng = np.random.RandomState(0)
files = sorted(glob.glob(C + 'train/*.npz')); files = [f for f in files if not f.endswith('.tmp.npz')]
if os.environ.get('MAXF'): files = files[:int(os.environ['MAXF'])]
FL = []
for f in files:
    d = np.load(f); G = torch.from_numpy(np.load(f[:-4] + '.G.npy'))
    kid = d['kid']; ks = np.unique(kid)
    FL.append(dict(G=G, R=torch.from_numpy(d['R']).double(), p=torch.from_numpy(d['p']).double(), K=torch.from_numpy(d['K']).double(), pts=d['pts'], kid=kid, ks=ks))
print('flights', len(FL), flush=True)
enc = mkenc(c1, c2).to(dev); print('macs', enc.macs(), flush=True)
opt = torch.optim.Adam(enc.parameters(), 2e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
def blur(x, s):
    if s < 0.3: return x
    r = int(math.ceil(3 * s)); a = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32); k = torch.exp(-a * a / (2 * s * s)); k /= k.sum()
    x = Fn.conv2d(Fn.pad(x, (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1)); return Fn.conv2d(Fn.pad(x, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1))
def aug(x):  # x (1,1,H,W) in [0,1]
    g = np.random.uniform(0.6, 1.5); ga = np.random.uniform(0.7, 1.4); o = np.random.uniform(-0.1, 0.1)
    x = (x.clamp(1e-4, 1) ** ga) * g + o
    if np.random.rand() < 0.5: x = blur(x, np.random.uniform(0.5, 3.0))
    return (x + 0.01 * torch.randn_like(x)).clamp(0, 1)
o5 = offs(2, dev); W = 6; ar = torch.arange(-W, W + 1, device=dev, dtype=torch.float32); yy, xx = torch.meshgrid(ar, ar, indexing='ij'); cand = torch.stack([xx, yy], -1).reshape(1, -1, 2)
def desc(Mb, fi, pos):  # pos (B,P,2) -> (B,P,25C) normalized
    B_, P = pos.shape[:2]; d = samp(Mb, fi, (pos[:, :, None, :] + o5[None]).reshape(B_, -1, 2)).reshape(B_, P, -1)
    d = d - d.mean(2, keepdim=True); return d / (d.norm(dim=2, keepdim=True) + 1e-5)
t0 = time.time(); TAU = float(os.environ.get('TAU', 0.07))
for it in range(steps):
    Bn = 10; Ms = []; srcs = []; tgts = []; pu = []; pg = []
    imgs = []; meta = []
    for b in range(Bn):
        while True:
            fl = FL[rng.randint(len(FL))]; N = fl['G'].shape[0]; k = int(rng.choice(fl['ks'])); n = int(rng.choice([1, 2, 3, 5, 8, 12, 20, 30, 40], p=[.15, .12, .12, .14, .12, .12, .1, .08, .05]))
            if rng.rand() < 0.5: n = -n
            j = k + n
            if j < 0 or j >= N: continue
            m = np.where(fl['kid'] == k)[0]
            if len(m) < 30: continue
            P = torch.from_numpy(fl['pts'][m]).double(); X = seed_world(fl, torch.full((len(m),), k), P[:, :2], P[:, 2])
            guv, gz = gt_proj(fl, k, X, torch.full((len(m),), j)); ok = (gz > 0.3) & (guv[:, 0] > 14) & (guv[:, 0] < 305) & (guv[:, 1] > 14) & (guv[:, 1] < 225) & (P[:, 0] > 14) & (P[:, 0] < 305) & (P[:, 1] > 14) & (P[:, 1] < 225)
            if ok.sum() < 20: continue
            sel = torch.where(ok)[0]; sel = sel[torch.randperm(len(sel))[:48]]
            break
        imgs.append(torch.stack([fl['G'][k], fl['G'][j]]).float().div(255)); pu.append(P[sel, :2].float()); pg.append(guv[sel].float())
    pad = max(len(x) for x in pu)
    I = torch.stack([torch.stack([aug(a[0].to(dev)[None, None])[0, 0], aug(a[1].to(dev)[None, None])[0, 0]]) for a in imgs]).to(dev)  # B,2,H,W
    E = enc(I.reshape(-1, 1, 240, 320)).permute(0, 2, 3, 1).reshape(Bn, 2, 120, 160, -1)
    loss = 0; lc = 0; lr_ = 0
    for b in range(Bn):
        Ma = E[b, 0:1]; Mb = E[b, 1:2]; fi = torch.zeros(1, dtype=torch.long, device=dev)
        s = pu[b].to(dev)[None] / 2; g = pg[b].to(dev)[None] / 2   # native 160 coords (stride-2 conv: x160 = x320/2)
        jit = (torch.rand_like(g) - 0.5) * 6
        c0 = torch.round(g + jit)
        ds = desc(Ma, fi, s); pos = c0[:, :, None, :] + cand[None]   # 1,P,169,2
        P_ = s.shape[1]; dt = desc(Mb, fi, pos.reshape(1, -1, 2)).reshape(1, P_, cand.shape[1], -1)
        sim = torch.einsum('bpd,bpkd->bpk', ds, dt) / TAU
        dist2 = ((pos - g[:, :, None, :]) ** 2).sum(-1); tg = torch.softmax(-dist2 / (2 * 0.7 ** 2), -1) * (dist2.min(-1, keepdim=True)[0] < 6.0)
        lp = torch.log_softmax(sim, -1); ce = -(tg * lp).sum(-1) / (tg.sum(-1) + 1e-9)
        pr = lp.exp(); ex = (pr[..., None] * pos).sum(2); reg = Fn.smooth_l1_loss(ex, g, reduction='none', beta=1.0).sum(-1)
        w = (dist2.min(-1)[0] < 6.0).float(); loss = loss + ((ce + 0.5 * reg) * w).sum() / (w.sum() + 1e-9) / Bn; lc += float((ce * w).sum() / (w.sum() + 1e-9)) / Bn
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if it % 200 == 0: print(it, round(float(loss), 4), round(lc, 4), round(time.time() - t0), flush=True)
    if (it + 1) % 2000 == 0 or it == steps - 1: torch.save(dict(sd=enc.state_dict(), c1=c1, c2=c2), f'ckpt_{name}.pt')
open(f'logs/train_{name}.done', 'w').write('1')
