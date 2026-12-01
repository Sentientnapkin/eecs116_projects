"""Probe B: A2 velocity net (8,16,24,32, pre=lo, 64x48) with / without a raw-IMU-window + gravity-in-body branch fused in the head.
Both nets train in lockstep on the SAME batches (same recipe), so the IMU effect is paired. No distillation, no old data.
  CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=3 python -B lvb.py --tag n100 --list lists/train100.txt --epochs 40
IMU extras (imu vector, 42 dims): accel/9.81 and gyro*sgn of the interval means at offsets -2..+3 around frame a (direction follows time
reversal), plus gravity direction in the body frame at a and b (gw = per-flight mean of R f, i.e. the filter's gravity estimate proxy).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/data/backups/rganapa/Sebastian/gen3/agents/smallnet/tools')
import lv5, lv4
from lv5 import SNet, macs, build_any, T, parse
from lv4 import D, weights, new_files, val_meta
HERE = Path(__file__).resolve().parent
OFFS = [-2, -1, 0, 1, 2, 3]
NIMU = len(OFFS) * 6 + 6
MASK = torch.ones(NIMU)

def add_gw(Dd):
    """per-flight gravity direction in the Rcum frame: normalised mean of R f over all anchors of the flight (both phases)."""
    Rf = torch.einsum('nij,nj->ni', Dd.R, Dd.f); nf = int(Dd.fid.max()) + 1
    s = torch.zeros(nf, 3, device=Dd.R.device).index_add_(0, Dd.fid, Rf)
    Dd.gw = F.normalize(s, dim=1)[Dd.fid]          # per anchor
    return Dd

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

class INet(SNet):
    """SNet + IMU window MLP fused into the head (extra 42->32 branch)."""
    def __init__(self, c, imu=True):
        super().__init__(c); self.imu = imu
        if imu:
            ci = self.head[0].in_features; hid = int(c['hid'])
            self.fi = nn.Sequential(nn.Linear(NIMU, 32), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(ci + 32, hid), nn.ReLU(), nn.Linear(hid, 12))
    def forward(self, img, vec, imu):
        z = self.cnn(img); parts = [z.flatten(1), self.fv(vec)]
        if self.imu: parts.append(self.fi(imu))
        o = self.head(torch.cat(parts, 1)).view(-1, 2, 6)
        return o[..., :3], o[..., 3:].clamp(-7, 4)

def batch(Dd, g, train, rev, c, fl=None):
    img, vec, tgt = build_any(Dd, g, train, rev, c); imu = imu_feats(Dd, g, rev)
    imu = imu * MASK
    if fl is not None:
        i2, v2, t2 = lv5.flip(img[fl], vec[fl], tgt[fl], int(c['cin']))
        img = img.clone(); vec = vec.clone(); tgt = tgt.clone(); imu = imu.clone()
        img[fl], vec[fl], tgt[fl] = i2, v2, t2; imu[fl] = flip_imu(imu[fl])
    return img, vec, tgt, imu

@torch.no_grad()
def predict(nets, c, Dd, st, bs=4096):
    for n in nets: n.eval()
    res = [([], [], []) for _ in nets]
    for i in range(0, len(st), bs):
        g = st[i:i + bs]; img, vec, t, imu = batch(Dd, g, False, None, c)
        for j, n in enumerate(nets):
            mu, lv = n(img, vec, imu); res[j][0].append(mu[:, 1]); res[j][1].append(lv[:, 1]); res[j][2].append(t[:, 1])
    return [tuple(torch.cat(x) for x in r) for r in res]

def rmse_groups(mu, y, Dd, st, v90):
    e2 = ((mu - y) ** 2).sum(-1).cpu().numpy(); names = np.array(Dd.names)[Dd.fid[st].cpu().numpy()]
    env = np.array([n.split('-')[1] for n in names]); m90 = np.array([n in v90 for n in names])
    out = {}
    for nm, m in [('val', np.ones_like(m90)), ('val90', m90)]:
        out[nm] = dict(all=float(np.sqrt(e2[m].mean())), mean=float(np.sqrt(e2[m]).mean()),
                       **{k: float(np.sqrt(e2[m & (env == k)].mean())) for k in ('ro', 'fo', 'wa') if (m & (env == k)).any()})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--list', required=True)
    ap.add_argument('--epochs', type=int, default=80); ap.add_argument('--steps', type=int, default=400); ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--beta', type=float, default=0.5); ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--rev', type=float, default=0.3); ap.add_argument('--mirror', type=float, default=0.5)
    ap.add_argument('--mask', default='none', help='nogrv: zero gravity dims; nowin: zero window dims except offsets 0,1 (already in vec)'); ap.add_argument('--only_imu', type=int, default=0)
    ap.add_argument('--offs', default='-2,-1,0,1,2,3', help='IMU window offsets (anchors, 0.25 s each) relative to frame a; causal = -4,-3,-2,-1,0,1')
    ap.add_argument('--lr', type=float, default=4e-3); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); dev = 'cuda'; torch.set_num_threads(3)
    global MASK, OFFS, NIMU
    OFFS = [int(x) for x in a.offs.split(',')]; NIMU = len(OFFS) * 6 + 6; MASK = torch.ones(NIMU)
    if a.mask == 'nogrv': MASK[-6:] = 0
    if a.mask == 'nowin': MASK[:len(OFFS) * 6] = 0
    MASK = MASK.to(dev)
    c = parse('x:chs=8,16,24,32;pre=lo')[0]
    allnew, _ = new_files(); keep = [l.strip() for l in open(a.list) if l.strip()]; have = {f.stem: f for f in allnew}; files = [have[n] for n in keep]
    t0 = time.time(); tr = add_gw(D(files, dev, (0, 2), [1] * len(files)))
    vk = set(l.strip() for l in open(lv4.A2 / 'lists/val749.txt')); vfiles = [f for f in sorted((lv4.A / 'cache/val').glob('*.npz')) if f.stem in vk]
    va = add_gw(D(vfiles, dev, (0,))); trs, vas = tr.starts(), va.starts()
    v90 = set(l.strip() for l in open('/data/backups/rganapa/Sebastian/tmp/v90ids_pb.txt'))
    w = weights(tr, trs, a.alpha, [0, 1.0]); vm = val_meta()
    print(a.tag, 'flights', len(files), 'anchors', len(trs), 'val', len(vfiles), len(vas), f'load {time.time()-t0:.0f}s', flush=True)
    names = ['imu'] if a.only_imu else ['noimu', 'imu']; nets, opts, scheds, best = [], [], [], []
    tot = a.epochs * a.steps; out = HERE / 'runs' / a.tag; out.mkdir(parents=True, exist_ok=True)
    for nm in names:
        torch.manual_seed(a.seed); n = INet(c, imu=(nm == 'imu')).to(dev); nets.append(n)
        o = torch.optim.AdamW(n.parameters(), lr=a.lr, weight_decay=1e-4); opts.append(o)
        scheds.append(torch.optim.lr_scheduler.OneCycleLR(o, max_lr=a.lr, total_steps=tot, pct_start=0.1)); best.append((1e9, -1))
        print(nm, 'params', sum(p.numel() for p in n.parameters()), 'macs', macs(n, c) + (NIMU * 32 + 32 * int(c['hid']) if nm == 'imu' else 0), flush=True)
    logs = [[] for _ in nets]
    for ep in range(a.epochs):
        for n in nets: n.train()
        tl = [0.0] * len(nets)
        for _ in range(a.steps):
            g = trs[torch.multinomial(w, a.bs, replacement=True)]
            rev = torch.rand(a.bs, device=dev) < a.rev; fl = torch.rand(a.bs, device=dev) < a.mirror
            img, vec, tgt, imu = batch(tr, g, True, rev, c, fl)
            for j, n in enumerate(nets):
                mu, lv = n(img, vec, imu)
                if ep >= 1: loss = (T.nll(mu, lv, tgt) * (torch.exp(lv.detach()) ** a.beta)).sum(-1).mean(-1).mean()
                else: loss = (0.5 * (mu - tgt) ** 2).sum(-1).mean()
                opts[j].zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(), 5.0); opts[j].step(); scheds[j].step(); tl[j] += loss.item()
        preds = predict(nets, c, va, vas)
        for j, n in enumerate(nets):
            r = lv4.report(*preds[j], va, vas, vm); logs[j].append(dict(epoch=ep, train=tl[j] / a.steps, val=r['all']))
            print(f"ep {ep} {names[j]:6s} train {tl[j]/a.steps:.3f} val {r['all']:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if r['all'] < best[j][0]: best[j] = (r['all'], ep); torch.save(n.state_dict(), out / f'{names[j]}_best.pt')
    res = {}
    for j, n in enumerate(nets):
        n.load_state_dict(torch.load(out / f'{names[j]}_best.pt'))
    preds = predict(nets, c, va, vas)
    for j, nm in enumerate(names):
        r = lv4.report(*preds[j], va, vas, vm); g = rmse_groups(preds[j][0], preds[j][2], va, vas, v90)
        res[nm] = dict(best_epoch=best[j][1], report=r, rmse=g, log=logs[j]); print('DONE', a.tag, nm, 'ep', best[j][1], 'mean', round(r['all'], 4), json.dumps(g), flush=True)
    json.dump(dict(args=vars(a), flights=len(files), res=res), open(out / 'result.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
