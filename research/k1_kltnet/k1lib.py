import sys, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, '/data/backups/rganapa/Sebastian/eecs116_projects/research/e2_embed_track')
from e2lib import samp, gt_proj, seed_world, offs, klt, Maps, load_flight
CK = '/data/backups/rganapa/Sebastian/tmp/k1cache/'
# ---------------- stage 1: low-res dense residual flow (64x48), on gyro(GT-rot)-derotated prev frame
class Flow(nn.Module):
    def __init__(s, c=12, R=3):
        super().__init__(); s.R = R; n = (2 * R + 1) ** 2
        s.e1 = nn.Conv2d(1, 8, 3, 1, 1); s.e2 = nn.Conv2d(8, c, 3, 1, 1)
        s.h1 = nn.Conv2d(n + c, 24, 1); s.h2 = nn.Conv2d(24, 24, 3, 1, 1); s.h3 = nn.Conv2d(24, 2, 3, 1, 1)
        s.c = c
    def enc(s, x): return s.e2(Fn.relu(s.e1(x - 0.5)))
    def forward(s, It, Iw):  # (B,1,48,64) each -> flow (B,2,48,64) in 64x48 px units (residual translation flow)
        ft = s.enc(It); fw = s.enc(Iw); R = s.R; fwp = Fn.pad(fw, (R,) * 4)
        H, W = ft.shape[2:]
        corr = torch.stack([(ft * fwp[:, :, R + dy:R + dy + H, R + dx:R + dx + W]).sum(1) for dy in range(-R, R + 1) for dx in range(-R, R + 1)], 1) / math.sqrt(s.c)
        # correlation index: shift d means wrapped-prev sample at x+d matches cur at x -> flow cur->prev = d; position in cur of prev feature = x - d
        h = Fn.relu(s.h1(torch.cat([corr, ft], 1))); h = Fn.relu(s.h2(h)); return s.h3(h)
    def macs(s, H=48, W=64):
        n = (2 * s.R + 1) ** 2; return H * W * (9 * 8 + 72 * s.c * 2 // 2 + 2 * 0 + n * s.c + (n + s.c) * 24 + 9 * 24 * 24 + 9 * 24 * 2)
def derot_warp(Iprev, Hinv, W=64, Hh=48):
    """Iprev (B,1,Hh,W) low-res; Hinv (B,3,3) maps cur px (low-res coords) -> prev px. returns warped prev sampled at cur grid."""
    B = Iprev.shape[0]; ys, xs = torch.meshgrid(torch.arange(Hh, device=Iprev.device, dtype=torch.float32), torch.arange(W, device=Iprev.device, dtype=torch.float32), indexing='ij')
    p = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(1, -1, 3).expand(B, -1, -1)
    q = torch.einsum('bij,bnj->bni', Hinv, p); q = q[..., :2] / q[..., 2:3].clamp(min=1e-3)
    g = torch.stack([q[..., 0] / (W - 1) * 2 - 1, q[..., 1] / (Hh - 1) * 2 - 1], -1).reshape(B, Hh, W, 2)
    return Fn.grid_sample(Iprev, g, align_corners=True, padding_mode='border')
def to_low(x320):  # (B,240,320)->(B,1,48,64) avg pool 5
    return Fn.avg_pool2d(x320[:, None], 5)
def lowH(K, Rrel):
    """K(3,3) full-res 320x240 intrinsics, Rrel (B,3,3): x_cur = K Rrel K^-1 x_prev (full-res). Return Hinv for low-res coords: cur_low -> prev_low. low = (full+0.5)/5-0.5."""
    S = torch.tensor([[1 / 5., 0, -0.4], [0, 1 / 5., -0.4], [0, 0, 1]], dtype=K.dtype, device=K.device); Si = torch.linalg.inv(S)
    Hfull = K @ Rrel @ torch.linalg.inv(K)           # prev->cur full
    Hl = S @ Hfull @ Si; return torch.linalg.inv(Hl)  # cur->prev, low
def flow_at(flow, xcur):
    """flow (B,2,48,64) in low px; xcur (B,P,2) full-res coords -> residual displacement full-res (B,P,2) (prev px = cur px + flow => cur = prev - flow)"""
    B = flow.shape[0]; xl = (xcur + 0.5) / 5 - 0.5
    g = torch.stack([xl[..., 0] / 63 * 2 - 1, xl[..., 1] / 47 * 2 - 1], -1)[:, :, None]
    f = Fn.grid_sample(flow, g, align_corners=True, padding_mode='border')[..., 0].permute(0, 2, 1)
    return -f * 5.0
# ---------------- stage 2: anchored-patch refiner
NS = 9
def mkcells():
    a = torch.arange(-4, 5, dtype=torch.float32); yy, xx = torch.meshgrid(a, a, indexing='ij'); return torch.stack([xx, yy], 0)  # 2,9,9
class Refiner(nn.Module):
    def __init__(s, C=24, nsc=12):
        super().__init__(); s.C = C; s.nsc = nsc
        s.c1 = nn.Conv2d(4, C, 3, 1, 1); s.c2 = nn.Conv2d(C, C, 3, 1, 1); s.c3 = nn.Conv2d(C, C, 3, 1, 1); s.hd = nn.Conv2d(C, 3, 1)
        s.m1 = nn.Linear(2 * C + nsc, 48); s.m2 = nn.Linear(48, 4)
        s.register_buffer('cells', mkcells())
        with torch.no_grad(): s.m2.bias.copy_(torch.tensor([math.log(1 / 0.7), math.log(1 / 0.7), 0., 0.]))
    def forward(s, ncc, sc):
        """ncc (N,2,9,9) [first-obs, prev]; sc (N,nsc). returns off (N,2), P (a,c,b), vlogit (N,)"""
        N = ncc.shape[0]; cc = s.cells[None].expand(N, -1, -1, -1) / 4
        h = Fn.relu(s.c1(torch.cat([ncc, cc], 1))); h = Fn.relu(s.c2(h)); h = Fn.relu(s.c3(h))
        o = s.hd(h); w = torch.softmax(o[:, 0].reshape(N, -1), 1).reshape(N, 1, 9, 9)
        d = torch.tanh(o[:, 1:3]) * 1.5
        off = (w * (s.cells[None] + d)).sum((2, 3)); var = (w * (s.cells[None] + d - off[:, :, None, None]) ** 2).sum((2, 3))
        g = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        z = s.m2(Fn.relu(s.m1(torch.cat([g, sc, var], 1))))  # nsc includes everything but var? sc has nsc-2 entries
        return off, z[:, :3], z[:, 3]
    def macs(s): C = s.C; return 81 * (4 * 9 * C + 9 * C * C * 2 + 3 * C) + (2 * C + s.nsc) * 48 + 48 * 4
_o9 = {}
def grid(r, dev):
    k = (r, str(dev))
    if k not in _o9:
        a = torch.arange(-r, r + 1, device=dev, dtype=torch.float32); yy, xx = torch.meshgrid(a, a, indexing='ij'); _o9[k] = torch.stack([xx, yy], -1).reshape(1, -1, 2)
    return _o9[k]
def patch(Gs, fi, xy, r):
    """Gs (F,H,W,1); fi (N,) ; xy (N,2) -> (N,2r+1,2r+1)"""
    n = xy.shape[0]; o = grid(r, xy.device); return samp(Gs, fi, xy[:, None] + o)[..., 0].reshape(n, 2 * r + 1, 2 * r + 1)
def nrm(p):
    p = p - p.mean((1, 2), keepdim=True); return p / (p.flatten(1).norm(dim=1)[:, None, None] + 1e-4)
def ncc_map(T, C):
    """T (N,9,9) raw; C (N,17,17) raw -> (N,9,9) NCC for shifts -4..4"""
    N = T.shape[0]; Tn = nrm(T).reshape(N, 81, 1)
    U = Fn.unfold(C[:, None], 9)  # N,81,81 (elements, positions)
    U = U - U.mean(1, keepdim=True); U = U / (U.norm(dim=1, keepdim=True) + 1e-4)
    return (U * Tn).sum(1).reshape(N, 9, 9)
def refine_inputs(Gs, f1, uv0, fp, xprev, fc, x, age, flowmag, T1=None, T0=None):
    if T1 is None: T1 = patch(Gs, f1, uv0, 4)
    if T0 is None: T0 = patch(Gs, fp, xprev, 4)
    C = patch(Gs, fc, x, 8)
    n1 = ncc_map(T1, C); n0 = ncc_map(T0, C)
    sd1 = T1.flatten(1).std(1); sdc = C[:, 4:13, 4:13].flatten(1).std(1)
    gx = T1[:, 1:-1, 2:] - T1[:, 1:-1, :-2]; gy = T1[:, 2:, 1:-1] - T1[:, :-2, 1:-1]; nn_ = (sd1 ** 2 * 49 * 4 + 1e-4)
    st = torch.stack([(gx * gx).sum((1, 2)) / nn_, (gx * gy).sum((1, 2)) / nn_, (gy * gy).sum((1, 2)) / nn_], 1)
    sc = torch.cat([torch.log(sd1 + 1e-3)[:, None], torch.log(sdc + 1e-3)[:, None], st, torch.log1p(age)[:, None], flowmag[:, None] / 4,
                    n1.flatten(1).amax(1)[:, None], n0.flatten(1).amax(1)[:, None], (n1[:, 4, 4])[:, None]], 1)  # 9 scalars; var adds 2 -> nsc=11
    return torch.stack([n1, n0], 1), sc
def step_refine(net, Gs, f1, uv0, fp, xprev, fc, xpred, age, flowmag, iters=2):
    """returns list of (x_i_in, off, P, vlogit) per iteration; final position = x_in_last + off_last"""
    T1 = patch(Gs, f1, uv0, 4); T0 = patch(Gs, fp, xprev, 4); x = xpred; outs = []
    for i in range(iters):
        ncc, sc = refine_inputs(Gs, f1, uv0, fp, xprev, fc, x, age, flowmag, T1, T0)
        off, P, vl = net(ncc, sc); outs.append((x, off, P, vl, ncc)); x = x + off.detach() if i < iters - 1 else x + off
    return outs, x
def nll(P, e):
    """P (N,3)=[a,c,b] precision chol: p11=e^a,p22=e^c,p21=b ; e (N,2). 0.5|P^T e|^2 - a - c ; P^T e = [p11 e0 + p21 e1, p22 e1]"""
    a, c, b = P[:, 0], P[:, 1], P[:, 2]; u = torch.exp(a) * e[:, 0] + b * e[:, 1]; v = torch.exp(c) * e[:, 1]
    return 0.5 * (u * u + v * v) - a - c, u * u + v * v  # nll, mahalanobis^2
