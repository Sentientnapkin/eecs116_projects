"""ft.py: stage 2 = fine-tune a stage-1 velocity net THROUGH a differentiable IMU+velocity ESKF on 10-20 s windows.
Attitude is the ESTIMATED gyro-integrated Rcum of the cache (not GT); gravity = causal EMA of R f; state (p, v, accel bias) in the Rcum frame;
the net measures body velocity at every `per`-th anchor (0.25 s apart; per=5/6 -> 1.25-1.5 s = 25-30 frames), sigma = pscale * exp(lv).
GT position in the same frame = integral of Rcum*vb (so attitude errors are in the data).  Loss = traj position error + lam * NLL.
  CUDA_VISIBLE_DEVICES=7 python -B ft.py --tag ft1 --init runs/s1/imu_best.pt --cfg 'imu:imu=1' --steps 3000
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lvt, lv4
from lvt import *
DT = 0.25

def gt_pos(Dd):
    """per-anchor GT position in the Rcum frame, integrated per flight segment (trapezoid of R vb); zero at segment start."""
    vw = torch.einsum('nij,nj->ni', Dd.R, Dd.vb); p = torch.zeros_like(vw)
    st = torch.nonzero(Dd.pos == 0).squeeze(1); ln = Dd.len[st]; m = int(ln.max()); cur = torch.zeros(len(st), 3, device=vw.device)
    for t in range(1, m):
        ok = ln > t; idx = (st + t)[ok]; cur[ok] = cur[ok] + 0.5 * (vw[idx] + vw[idx - 1]) * DT; p[idx] = cur[ok]
    Dd.pw = p; Dd.vw = vw; return Dd

def rotcov(R, d):  # R diag(d) R^T
    return torch.einsum('bij,bj,bkj->bik', R, d, R)

def rollout(Dd, net, cfg, s, nupd, per, pscale, q_v=0.02, q_b=1e-6, grad=True, return_meas=False):
    """s (B,) start anchors (flat idx); returns est pos (B,nupd+1,3), gt pos rel. start, NLL aux, per-meas (mu, lv, y)."""
    B = len(s); dev = s.device; I3 = torch.eye(3, device=dev)
    # net outputs at anchors s+per, s+2per, ... (pair g=b-1 -> measurement at b)
    ks = torch.arange(per, nupd + 1, per, device=dev); bidx = s[:, None] + ks[None]           # (B,M)
    gidx = (bidx - 1).reshape(-1)
    img, vec, tgt, imu = lvt.batch(Dd, gidx, grad, None, cfg, None, None)
    with torch.set_grad_enabled(grad):
        mu, lv = net(img, vec, imu)
    mu = mu[:, 1].view(B, -1, 3); lv = lv[:, 1].view(B, -1, 3); y = tgt[:, 1].view(B, -1, 3)
    nll = (0.5 * lv + 0.5 * (mu - y) ** 2 * torch.exp(-lv)).mean()
    x = torch.zeros(B, 9, device=dev); x[:, 3:6] = Dd.vw[s] + 0.1 * torch.randn(B, 3, device=dev) * 0
    P = torch.zeros(B, 9, 9, device=dev); P[:, 3:6, 3:6] = I3 * 0.2 ** 2; P[:, 0:3, 0:3] = I3 * 1e-4; P[:, 6:9, 6:9] = I3 * 0.05 ** 2
    ests = [x[:, 0:3]]; mi = 0
    for k in range(nupd):
        a = s + k; R = Dd.R[a]; dV = Dd.V[a + 1] - Dd.V[a]; gv = 9.81 * Dd.gw[a]
        acc = dV - gv * DT - torch.einsum('bij,bj->bi', R, x[:, 6:9]) * DT
        p = x[:, 0:3] + x[:, 3:6] * DT + 0.5 * acc * DT; v = x[:, 3:6] + acc
        x = torch.cat([p, v, x[:, 6:9]], 1)
        Fm = torch.eye(9, device=dev).expand(B, 9, 9).clone(); Fm[:, 0:3, 3:6] = I3 * DT; Fm[:, 3:6, 6:9] = -R * DT; Fm[:, 0:3, 6:9] = -0.5 * R * DT * DT
        P = Fm @ P @ Fm.transpose(1, 2); P = P + torch.diag_embed(torch.cat([torch.zeros(3, device=dev), torch.full((3,), q_v * DT, device=dev), torch.full((3,), q_b * DT, device=dev)]))[None]
        if (k + 1) % per == 0 and (k + 1) // per <= mu.shape[1]:
            j = (k + 1) // per - 1; Rb = Dd.R[s + k + 1]
            z = torch.einsum('bij,bj->bi', Rb, mu[:, j]); Rm = rotcov(Rb, torch.exp(lv[:, j]) * pscale)
            H = torch.zeros(B, 3, 9, device=dev); H[:, :, 3:6] = I3
            S_ = H @ P @ H.transpose(1, 2) + Rm; Kg = torch.linalg.solve(S_, H @ P).transpose(1, 2)
            x = x + torch.einsum('bij,bj->bi', Kg, z - x[:, 3:6]); IKH = torch.eye(9, device=dev) - Kg @ H
            P = IKH @ P @ IKH.transpose(1, 2) + Kg @ Rm @ Kg.transpose(1, 2); P = 0.5 * (P + P.transpose(1, 2))
        ests.append(x[:, 0:3])
    est = torch.stack(ests, 1); ar = s[:, None] + torch.arange(nupd + 1, device=dev)[None]
    gt = Dd.pw[ar] - Dd.pw[s][:, None]
    return est, gt, nll, (mu, lv, y)

def windows(Dd, nupd, stride):
    """deterministic eval windows over a D (phase-0 flights): all non-overlapping starts, skipping the first 8 s."""
    out = []; st = torch.nonzero(Dd.pos == 0).squeeze(1).cpu().numpy(); ln = Dd.len[st].cpu().numpy()
    for s, l in zip(st, ln):
        for t in range(32, l - nupd - 1, stride): out.append(s + t)
    return torch.tensor(out, device=Dd.R.device)

@torch.no_grad()
def evaluate(Dd, net, cfg, ids, nupd, per, pscale):
    net.eval(); ss = windows(Dd, nupd, nupd); names = np.array(Dd.names)[Dd.fid[ss].cpu().numpy()]
    m = np.array([n in ids for n in names]); ss = ss[torch.tensor(m, device=ss.device)]; names = names[m]; E = []
    for i in range(0, len(ss), 64):
        est, gt, _, _ = rollout(Dd, net, cfg, ss[i:i + 64], nupd, per, pscale, grad=False); E.append((est - gt).norm(dim=-1).cpu())
    E = torch.cat(E); env = np.array([n.split('-')[1] for n in names]); r = {}
    for k, nm in (('ro', 'R'), ('wa', 'W'), ('fo', 'F')):
        mm = torch.tensor(env == k); r[nm] = dict(end=float(E[mm, -1].mean()), traj=float(E[mm].mean()), n=int(mm.sum()))
    r['all'] = dict(end=float(E[:, -1].mean()), traj=float(E.mean()), n=len(E))
    r['weighted_end'] = 0.5 * r['R']['end'] + 0.25 * r['W']['end'] + 0.25 * r['F']['end']
    return r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--init', required=True); ap.add_argument('--cfg', required=True)
    ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--lam', type=float, default=0.3); ap.add_argument('--per', type=int, default=5); ap.add_argument('--pscale', type=float, default=1.0)
    ap.add_argument('--list', default=str(HERE / 'lists/train_notwin.txt')); ap.add_argument('--nflights', type=int, default=3000)
    ap.add_argument('--evalonly', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); dev = 'cuda'; torch.set_num_threads(3); torch.manual_seed(a.seed); np.random.seed(a.seed)
    cfg = parse(a.cfg)[0]; out = HERE / 'runs' / a.tag; out.mkdir(parents=True, exist_ok=True)
    allnew, _ = new_files(); keep = [l.strip() for l in open(a.list) if l.strip()]; have = {f.stem: f for f in allnew}; nf_ = [have[n] for n in keep if n in have]
    rng = np.random.default_rng(a.seed); nf_ = [nf_[i] for i in sorted(rng.permutation(len(nf_))[:a.nflights])]
    t0 = time.time(); tr = gt_pos(add_gw(D(nf_, dev, (0,), [1] * len(nf_))))
    vk = set(l.strip() for l in open(lv4.A2 / 'lists/val749.txt')); vfiles = [f for f in sorted((lv4.A / 'cache/val').glob('*.npz')) if f.stem in vk]
    v90 = set(l.strip() for l in open('/data/backups/rganapa/Sebastian/tmp/v90ids_pb.txt')); vfiles = [f for f in vfiles if f.stem in v90]
    va = gt_pos(add_gw(D(vfiles, dev, (0,)))); print('loaded', len(nf_), len(vfiles), f'{time.time()-t0:.0f}s', flush=True)
    net = make(cfg).to(dev); net.load_state_dict(torch.load(a.init, map_location=dev)); res = {'args': vars(a)}
    def ev(name, ps):
        res[name] = {f'{T}s': evaluate(va, net, cfg, v90, T * 4, a.per, ps) for T in (10, 20)}
        print(name, 'pscale', ps, json.dumps({k: (round(v['all']['end'], 3), round(v['weighted_end'], 3)) for k, v in res[name].items()}), flush=True)
    for ps in (0.5, 1.0, 2.0, 4.0): ev(f'pre_ps{ps}', ps)
    if a.evalonly: json.dump(res, open(out / 'result.json', 'w'), indent=1); return
    net.eval(); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    st_all = torch.nonzero((tr.pos + 82 < tr.len) & (tr.pos >= 8)).squeeze(1); sp = tr.vw[st_all].norm(dim=-1)
    for it in range(a.steps):
        nupd = 40 if it % 2 == 0 else 80
        ok = st_all[(tr.pos[st_all] + nupd + 2 < tr.len[st_all])]
        s = ok[torch.randint(0, len(ok), (a.bs,), device=dev)]
        est, gt, nll, _ = rollout(tr, net, cfg, s, nupd, a.per, a.pscale)
        e = (est - gt).norm(dim=-1); loss = torch.sqrt(e ** 2 + 1e-4).mean() + a.lam * nll
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sch.step()
        if it % 50 == 0: print(it, a.steps, f'loss {loss.item():.3f} end {e[:, -1].mean().item():.3f} nll {nll.item():.3f} {time.time()-t0:.0f}s', flush=True)
        if (it + 1) % 1000 == 0: torch.save(net.state_dict(), out / 'ft.pt')
    torch.save(net.state_dict(), out / 'ft.pt')
    for ps in (0.5, 1.0, 2.0): ev(f'post_ps{ps}', ps)
    json.dump(res, open(out / 'result.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
