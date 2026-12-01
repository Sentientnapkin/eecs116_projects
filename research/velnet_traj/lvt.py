"""lvt.py: stage-1 (per-window NLL) training of A2-size velocity nets in lockstep, arms differ by
  imu=0|1   causal IMU-window branch (offsets -4..1 anchors around frame a, i.e. only data up to frame b) + body-frame gravity from a CAUSAL EMA of R f
  f3=0|1    third frame (a-1, 0.25 s before the reference frame) warped into frame a (7 input channels)
  chs       conv widths (A2 = 8,16,24,32), hid
Built on gen3/agents/smallnet/tools/lv5.py + paradigm_diag/probe_b/lvb.py (same data D / sampling / time-reversal / mirror aug).
  CUDA_VISIBLE_DEVICES=7 python -B lvt.py --tag s1 --cfgs 'base:imu=0|imu:imu=1|imuf3:imu=1;f3=1' --epochs 160
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/data/backups/rganapa/Sebastian/gen3/agents/smallnet/tools')
import lv5, lv4
from lv4 import T, D, weights, old_files, new_files, val_meta, H0, W0
HERE = Path(__file__).resolve().parent
OFFS = [-4, -3, -2, -1, 0, 1]
NIMU = len(OFFS) * 6 + 6
EMA_A = 1 / 20.

def add_gw(Dd):
    """causal gravity direction in the Rcum frame: EMA (tau 20 anchors = 5 s) of R f per flight segment, unit vector, init = first anchor."""
    Rf = torch.einsum('nij,nj->ni', Dd.R, Dd.f); pos = Dd.pos; n = len(pos)
    st = torch.nonzero(pos == 0).squeeze(1); ln = Dd.len[st]; out = torch.zeros_like(Rf)
    m = int(ln.max()); cur = Rf[st].clone(); out[st] = cur
    for t in range(1, m):
        ok = ln > t; idx = (st + t)[ok]
        cur[ok] = (1 - EMA_A) * cur[ok] + EMA_A * Rf[idx]; out[idx] = cur[ok]
    Dd.gw = F.normalize(out, dim=1); return Dd

def imu_feats(Dd, g, rev):
    B = len(g); dev = g.device
    s = (1 - 2 * rev.float()) if rev is not None else torch.ones(B, device=dev)
    sg = s.view(B, 1); pos = Dd.pos[g]; ln = Dd.len[g]
    fs, gs = [], []
    for k in OFFS:
        off = (s * k).long(); tgt = (pos + off).clamp(min=0); tgt = torch.minimum(tgt, ln - 1); idx = g + (tgt - pos)
        fs.append(Dd.f[idx] / 9.81); gs.append(Dd.g[idx] * sg)
    a = torch.where(rev, g + 1, g) if rev is not None else g
    b = torch.where(rev, g, g + 1) if rev is not None else g + 1
    gb = [torch.einsum('bji,bj->bi', Dd.R[x], Dd.gw[x]) for x in (a, b)]
    return torch.cat([torch.cat([f, q], 1) for f, q in zip(fs, gs)] + gb, 1)

def flip_imu(x):
    sv = torch.tensor([1, -1, 1.], device=x.device); sa = torch.tensor([-1, 1, -1.], device=x.device)
    return x * torch.cat([sv, sa] * len(OFFS) + [sv, sv])

def warp(Dd, fr_src, g, a, c, h, w, f):
    """warp gray frame c (B,h,w) into frame a using the gyro-integrated rotation; returns (img (B,h,w), ok (B,h,w))."""
    B = len(g); dev = g.device
    v_, u_ = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32), torch.arange(w, device=dev, dtype=torch.float32), indexing='ij')
    s = 1.0 / f
    fx, fy = [Dd.K[g, i].view(B, 1, 1) * s for i in range(2)]
    cx, cy = [(Dd.K[g, i].view(B, 1, 1) + 0.5) * s - 0.5 for i in (2, 3)]
    ds = torch.stack([(u_ - cx) / fx, (v_ - cy) / fy, torch.ones(B, h, w, device=dev)], -1)
    Rb = Dd.R[a].transpose(1, 2) @ Dd.R[c]; Rc = Dd.Rbc.T @ Rb @ Dd.Rbc
    dk = torch.einsum('bji,bhwj->bhwi', Rc, ds); z = dk[..., 2].clamp(min=1e-3)
    uk = fx * dk[..., 0] / z + cx; vk = fy * dk[..., 1] / z + cy
    gx = (uk + 0.5) / w * 2 - 1; gy = (vk + 0.5) / h * 2 - 1
    out = F.grid_sample(fr_src[:, None], torch.stack([gx, gy], -1), mode='bilinear', padding_mode='zeros', align_corners=False)[:, 0]
    ok = ((gx.abs() <= 1) & (gy.abs() <= 1) & (dk[..., 2] > 1e-3)).float()
    return out, ok

def build3(Dd, g, train, rev, f3, res=64):
    """lv5.build_lo + optional third frame (the anchor before the reference frame a, in the direction of time of the sample)."""
    dev = g.device; B = len(g); f = 128 // res; h, w = H0 // f, W0 // f
    a, b = (g, g + 1) if rev is None else (torch.where(rev, g + 1, g), torch.where(rev, g, g + 1))
    sgn = (1 - 2 * rev.float()).view(B, 1) if rev is not None else torch.ones(B, 1, device=dev)
    ids = [a, b]
    if f3:
        s = (1 - 2 * rev.long()) if rev is not None else torch.ones(B, dtype=torch.long, device=dev)
        pa = Dd.pos[a]; tp = (pa - s).clamp(min=0); tp = torch.minimum(tp, Dd.len[a] - 1); c3 = a + (tp - pa); ids.append(c3)
    idx = torch.stack(ids, 1).cpu(); n = len(ids)
    fr = F.avg_pool2d(Dd.frames[idx.view(-1)].to(dev, non_blocking=True).view(B, n, H0, W0).float(), f)
    X = [fr[:, 0]]; M = []; allm = [torch.ones(B, 1, h, w, device=dev)]
    for j in range(1, n):
        o, ok = warp(Dd, fr[:, j], g, a, ids[j], h, w, f); X.append(o); M.append(ok[:, None]); allm.append(ok[:, None])
    X = torch.stack(X, 1); allm = torch.cat(allm, 1)
    mean = (X * allm).sum((2, 3), keepdim=True) / allm.sum((2, 3), keepdim=True).clamp(min=1)
    var = (((X - mean) * allm) ** 2).sum((2, 3), keepdim=True) / allm.sum((2, 3), keepdim=True).clamp(min=1)
    X = (X - mean) / (var.sqrt() + 5.0) * allm
    if train: X = X + 0.015 * torch.randn_like(X) * allm
    cu = torch.linspace(-1, 1, w, device=dev).view(1, 1, 1, w).expand(B, 1, h, w); cv = torch.linspace(-1, 1, h, device=dev).view(1, 1, h, 1).expand(B, 1, h, w)
    img = torch.cat([X] + M + [cu, cv], 1)            # x0, x1w, [x3w], M1, [M3], u, v
    Rs = Dd.R[a]
    dv = torch.einsum('bji,bj->bi', Rs, Dd.V[b] - Dd.V[a]) * sgn / (0.05 * 5 * 9.81)
    vec = torch.cat([Dd.f[a] / 9.81, Dd.g[a] * sgn, Dd.f[b] / 9.81, Dd.g[b] * sgn, dv, T.rot_vec(Rs.transpose(1, 2) @ Dd.R[b]), (Dd.fx[g] / 100.0).view(B, 1)], 1)
    tgt = torch.stack([Dd.vb[a], Dd.vb[b]], 1) * sgn.view(B, 1, 1)
    return img, vec, tgt

def flip3(img, vec, tgt, nimg):
    img = torch.cat([img[:, :nimg].flip(3), img[:, nimg:]], 1)
    sv = torch.tensor([1, -1, 1], device=vec.device, dtype=vec.dtype); sa = torch.tensor([-1, 1, -1], device=vec.device, dtype=vec.dtype)
    vec = vec * torch.cat([sv, sa, sv, sa, sv, sa, torch.ones(1, device=vec.device)])
    return img, vec, tgt * sv

class VNet(nn.Module):
    """A2-style conv stack (3x3 s2 + BN + ReLU) + vec MLP (+ IMU-window MLP) -> head (mu1,mu2,lv1,lv2)."""
    def __init__(self, chs, cin, hid=128, fvd=32, imu=False, res=64):
        super().__init__()
        ci = cin; L = []
        for co in chs: L += [nn.Conv2d(ci, co, 3, 2, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]; ci = co
        self.cnn = nn.Sequential(*L); h, w = 48, 64
        for _ in chs: h, w = (h + 1) // 2, (w + 1) // 2
        self.fv = nn.Sequential(nn.Linear(19, fvd), nn.ReLU()); self.imu = imu; ex = 0
        if imu: self.fi = nn.Sequential(nn.Linear(NIMU, 32), nn.ReLU()); ex = 32
        self.head = nn.Sequential(nn.Linear(ci * h * w + fvd + ex, hid), nn.ReLU(), nn.Linear(hid, 12))
    def forward(self, img, vec, imu=None):
        parts = [self.cnn(img).flatten(1), self.fv(vec)]
        if self.imu: parts.append(self.fi(imu))
        o = self.head(torch.cat(parts, 1)).view(-1, 2, 6)
        return o[..., :3], o[..., 3:].clamp(-7, 4)

def macs(n, cin, res=64):
    h, w = 48, 64; m = 0
    for mod in n.cnn:
        if isinstance(mod, nn.Conv2d): h, w = (h + 1) // 2, (w + 1) // 2; m += h * w * mod.in_channels * mod.out_channels * 9
    for mod in n.modules():
        if isinstance(mod, nn.Linear): m += mod.in_features * mod.out_features
    return m

DEF = dict(chs='8,16,24,32', imu=0, f3=0, hid=128, lr=4e-3, seed=0, init='')
def parse(s):
    out = []
    for part in s.split('|'):
        name, _, kv = part.partition(':'); c = dict(DEF)
        for x in filter(None, kv.split(';')):
            k, v = x.split('='); c[k] = type(DEF[k])(v)
        c['name'] = name; out.append(c)
    return out

def make(c):
    cin = 5 + 2 * 0
    cin = (7 if c['f3'] else 5)
    return VNet([int(x) for x in c['chs'].split(',')], cin, int(c['hid']), 32, bool(c['imu']))

def batch(Dd, g, train, rev, c, fl=None, cache=None):
    k = (int(c['f3']), int(c['imu']))
    if cache is not None and k in cache: return cache[k]
    img, vec, tgt = build3(Dd, g, train, rev, int(c['f3']))
    imu = imu_feats(Dd, g, rev) if c['imu'] else torch.zeros(len(g), NIMU, device=g.device)
    if fl is not None:
        nimg = 5 if c['f3'] else 3
        i2, v2, t2 = flip3(img[fl], vec[fl], tgt[fl], nimg); img = img.clone(); vec = vec.clone(); tgt = tgt.clone(); imu = imu.clone()
        img[fl], vec[fl], tgt[fl] = i2, v2, t2; imu[fl] = flip_imu(imu[fl])
    if cache is not None: cache[k] = (img, vec, tgt, imu)
    return img, vec, tgt, imu

@torch.no_grad()
def predict(nets, cfgs, Dd, st, bs=4096):
    for n in nets: n.eval()
    res = [([], [], []) for _ in nets]
    for i in range(0, len(st), bs):
        g = st[i:i + bs]; cache = {}
        for j, (n, c) in enumerate(zip(nets, cfgs)):
            img, vec, t, imu = batch(Dd, g, False, None, c, None, cache); mu, lv = n(img, vec, imu)
            res[j][0].append(mu[:, 1]); res[j][1].append(lv[:, 1]); res[j][2].append(t[:, 1])
    return [tuple(torch.cat(x) for x in r) for r in res]

def rmse_groups(mu, y, lv, Dd, st, v90):
    e = (mu - y); e2 = (e ** 2).sum(-1).cpu().numpy(); names = np.array(Dd.names)[Dd.fid[st].cpu().numpy()]
    env = np.array([n.split('-')[1] for n in names]); m90 = np.array([n in v90 for n in names])
    z = (e / torch.exp(0.5 * lv)).pow(2).mean().sqrt().item(); out = {}
    for nm, m in [('val749', np.ones_like(m90)), ('val90', m90)]:
        out[nm] = dict(rmse3d=float(np.sqrt(e2[m].mean())), mean_norm=float(np.sqrt(e2[m]).mean()),
                       **{k: float(np.sqrt(e2[m & (env == k)].mean())) for k in ('ro', 'fo', 'wa') if (m & (env == k)).any()})
    out['zrms'] = z; return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--cfgs', required=True)
    ap.add_argument('--epochs', type=int, default=160); ap.add_argument('--steps', type=int, default=400); ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--beta', type=float, default=0.5); ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--old', type=float, default=0.15); ap.add_argument('--rev', type=float, default=0.3); ap.add_argument('--mirror', type=float, default=0.5)
    ap.add_argument('--list', default=str(HERE / 'lists/train_notwin.txt')); ap.add_argument('--nflights', type=int, default=0)
    a = ap.parse_args(); dev = 'cuda'; torch.set_num_threads(3); torch.manual_seed(0); np.random.seed(0)
    cfgs = parse(a.cfgs); out = HERE / 'runs' / a.tag; out.mkdir(parents=True, exist_ok=True)
    allnew, _ = new_files(); keep = [l.strip() for l in open(a.list) if l.strip()]; have = {f.stem: f for f in allnew}; nf_ = [have[n] for n in keep if n in have]
    if a.nflights: nf_ = nf_[:a.nflights]
    of = old_files() if a.old > 0 else []
    if a.nflights: of = of[:a.nflights // 3]
    files = of + nf_; grp = [0] * len(of) + [1] * len(nf_)
    t0 = time.time(); tr = add_gw(D(files, dev, (0, 2), grp))
    vk = set(l.strip() for l in open(lv4.A2 / 'lists/val749.txt')); vfiles = [f for f in sorted((lv4.A / 'cache/val').glob('*.npz')) if f.stem in vk]
    va = add_gw(D(vfiles, dev, (0,))); trs, vas = tr.starts(), va.starts()
    v90 = set(l.strip() for l in open('/data/backups/rganapa/Sebastian/tmp/v90ids_pb.txt'))
    w = weights(tr, trs, a.alpha, [a.old, 1 - a.old] if of else [0, 1.0]); vm = val_meta()
    print(a.tag, 'old', len(of), 'new', len(nf_), 'anchors', len(trs), 'val', len(vfiles), len(vas), f'load {time.time()-t0:.0f}s', flush=True)
    nets, opts, scheds, best = [], [], [], []; tot = a.epochs * a.steps
    for c in cfgs:
        torch.manual_seed(int(c['seed'])); n = make(c).to(dev); nets.append(n)
        o = torch.optim.AdamW(n.parameters(), lr=float(c['lr']), weight_decay=1e-4); opts.append(o)
        scheds.append(torch.optim.lr_scheduler.OneCycleLR(o, max_lr=float(c['lr']), total_steps=tot, pct_start=0.1)); best.append((1e9, -1))
        print('cfg', c['name'], json.dumps(c), 'params', sum(p.numel() for p in n.parameters()), 'macs', macs(n, 0) , flush=True)
    logs = [[] for _ in nets]
    for ep in range(a.epochs):
        for n in nets: n.train()
        tl = [0.0] * len(nets)
        for _ in range(a.steps):
            g = trs[torch.multinomial(w, a.bs, replacement=True)]
            rev = torch.rand(a.bs, device=dev) < a.rev; fl = torch.rand(a.bs, device=dev) < a.mirror; cache = {}
            for j, (n, c) in enumerate(zip(nets, cfgs)):
                img, vec, tgt, imu = batch(tr, g, True, rev, c, fl, cache)
                mu, lv = n(img, vec, imu)
                if ep >= 1: loss = (T.nll(mu, lv, tgt) * (torch.exp(lv.detach()) ** a.beta)).sum(-1).mean(-1).mean()
                else: loss = (0.5 * (mu - tgt) ** 2).sum(-1).mean()
                opts[j].zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(), 5.0); opts[j].step(); scheds[j].step(); tl[j] += loss.item()
        if ep % 4 == 3 or ep >= a.epochs - 12 or ep == 0:
            preds = predict(nets, cfgs, va, vas)
            for j, (n, c) in enumerate(zip(nets, cfgs)):
                e = (preds[j][0] - preds[j][2]).norm(dim=-1).mean().item(); logs[j].append(dict(epoch=ep, train=tl[j] / a.steps, val=e))
                print(f"ep {ep} {c['name']:8s} train {tl[j]/a.steps:.3f} val {e:.4f} ({time.time()-t0:.0f}s)", flush=True)
                if e < best[j][0]: best[j] = (e, ep); torch.save(n.state_dict(), out / f"{c['name']}_best.pt")
                torch.save(n.state_dict(), out / f"{c['name']}_last.pt")
    for j, (n, c) in enumerate(zip(nets, cfgs)): n.load_state_dict(torch.load(out / f"{c['name']}_best.pt"))
    preds = predict(nets, cfgs, va, vas); res = {}
    for j, c in enumerate(cfgs):
        g_ = rmse_groups(preds[j][0], preds[j][2], preds[j][1], va, vas, v90); res[c['name']] = dict(cfg=c, best_epoch=best[j][1], rmse=g_, log=logs[j])
        print('DONE', c['name'], 'ep', best[j][1], json.dumps(g_), flush=True)
        np.savez_compressed(out / f"{c['name']}_valpred.npz", mu=preds[j][0].cpu().numpy(), lv=preds[j][1].cpu().numpy(), y=preds[j][2].cpu().numpy(),
                            fid=va.fid[vas].cpu().numpy(), pos=va.pos[vas].cpu().numpy(), names=np.array(va.names))
    json.dump(dict(args=vars(a), res=res), open(out / 'result.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
