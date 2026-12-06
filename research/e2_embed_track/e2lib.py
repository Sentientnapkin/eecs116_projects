import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
C = '/data/backups/rganapa/Sebastian/tmp/e2cache/'
class Enc(nn.Module):
    """tiny encoder: 3x3 s2 conv 1->c1 (+leaky) -> 1x1 c1->c2. input (B,1,240,320) in [0,1] -> (B,c2,120,160)"""
    def __init__(s, c1=4, c2=4):
        super().__init__(); s.a = nn.Conv2d(1, c1, 3, 2, 1); s.b = nn.Conv2d(c1, c2, 1) if c2 else None
        s.c1, s.c2 = c1, c2
    def forward(s, x):
        x = Fn.leaky_relu(s.a(x - 0.5), 0.1)
        return s.b(x) if s.b is not None else x
    def macs(s): return 160 * 120 * (9 * s.c1 + (s.c1 * s.c2 if s.c2 else 0))
class EncD(nn.Module):
    """UPPER-BOUND capacity probe (not budget): 3x3 s2 1->w, two 3x3 w->w, 3x3 w->c2, ~70M MACs"""
    def __init__(s, w=16, c2=8):
        super().__init__(); s.a = nn.Conv2d(1, w, 3, 2, 1); s.b = nn.Conv2d(w, w, 3, 1, 1); s.c = nn.Conv2d(w, w, 3, 1, 1); s.d = nn.Conv2d(w, c2, 3, 1, 1); s.w, s.c2 = w, c2
    def forward(s, x):
        x = Fn.leaky_relu(s.a(x - 0.5), 0.1); x = Fn.leaky_relu(s.b(x), 0.1); x = Fn.leaky_relu(s.c(x), 0.1); return s.d(x)
    def macs(s): return 19200 * (9 * s.w + 18 * s.w * s.w + 9 * s.w * s.c2)
def mkenc(c1, c2): return EncD(c1 - 100, c2) if c1 > 100 else Enc(c1, c2)
def load_flight(path, dev):
    d = np.load(path + '.npz'); G = torch.from_numpy(np.load(path + '.G.npy')).to(dev)
    return dict(G=G, R=torch.from_numpy(d['R']).double().to(dev), p=torch.from_numpy(d['p']).double().to(dev), K=torch.from_numpy(d['K']).double().to(dev),
                pts=d['pts'], kid=d['kid'], name=str(d['name']))
def samp(M, fi, xy):
    """M (N,H,W,C) ; fi (B,) long ; xy (B,P,2) in px of M. bilinear, clamp."""
    N, H, W, Cc = M.shape
    x, y = xy[..., 0], xy[..., 1]; x0 = torch.floor(x); y0 = torch.floor(y); ax = (x - x0).unsqueeze(-1); ay = (y - y0).unsqueeze(-1)
    x0 = x0.long(); y0 = y0.long(); f = fi[:, None]
    def g(yy, xx): return M[f, yy.clamp(0, H - 1), xx.clamp(0, W - 1)]
    return (g(y0, x0) * (1 - ax) + g(y0, x0 + 1) * ax) * (1 - ay) + (g(y0 + 1, x0) * (1 - ax) + g(y0 + 1, x0 + 1) * ax) * ay
class Maps:
    """multi-level maps; level0 has scale s0 w.r.t. 320x240 coords. M[l] (N,H,W,C) fp32 w/ gradients."""
    def __init__(s, M0, s0, c0, levels=2):
        s.sl = [s0]; s.cl = [c0]; s.M = [M0]
        for l in range(1, levels): s.cl.append(0.5 * s.sl[-1] + s.cl[-1]); s.sl.append(2 * s.sl[-1])

        for l in range(1, levels):
            s.M.append(Fn.avg_pool2d(s.M[-1].permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1).contiguous())
        s.GX = []; s.GY = []
        for m in s.M:
            gy, gx = torch.gradient(m, dim=(1, 2)); s.GX.append(gx.contiguous()); s.GY.append(gy.contiguous())
    def to(s, x, l): return x * s.sl[l] + s.cl[l]
    def fr(s, x, l): return (x - s.cl[l]) / s.sl[l]
_off = {}
def offs(r, dev):
    k = (r, str(dev))
    if k not in _off:
        a = torch.arange(-r, r + 1, device=dev, dtype=torch.float32); yy, xx = torch.meshgrid(a, a, indexing='ij'); _off[k] = torch.stack([xx, yy], -1).reshape(1, -1, 2)
    return _off[k]
@torch.no_grad()
def klt(A, ia, xa, B, ib, xb, iters=5, r=4, maxdisp=8.0):
    """A,B Maps; ia,ib (n,) long frame idx; xa template pos (n,2) in 320 coords, xb init pos. returns q (n,2) 320 coords, ok (n,), relres (n,)"""
    dev = xa.device; n = xa.shape[0]; o = offs(r, dev); q0 = xb.clone(); q320 = xb.clone(); ok = torch.ones(n, dtype=torch.bool, device=dev); rel = torch.zeros(n, device=dev)
    for l in range(len(A.M) - 1, -1, -1):
        T = samp(A.M[l], ia, A.fr(xa, l)[:, None] + o)
        Tc = T - T.mean(1, keepdim=True); tn = Tc.pow(2).sum((1, 2)).sqrt() + 1e-6
        q = B.fr(q320, l)
        for it in range(iters):
            pp = q[:, None] + o
            I = samp(B.M[l], ib, pp); Jx = samp(B.GX[l], ib, pp); Jy = samp(B.GY[l], ib, pp)
            e = T - I
            hxx = (Jx * Jx).sum((1, 2)) + 1e-3; hyy = (Jy * Jy).sum((1, 2)) + 1e-3; hxy = (Jx * Jy).sum((1, 2))
            bx = (Jx * e).sum((1, 2)); by = (Jy * e).sum((1, 2)); det = hxx * hyy - hxy * hxy
            ok &= det > 1e-8
            dx = (hyy * bx - hxy * by) / det.clamp(min=1e-8); dy = (hxx * by - hxy * bx) / det.clamp(min=1e-8)
            d = torch.stack([dx, dy], 1).clamp(-2, 2); q = q + d
        q320 = B.to(q, l)
    pp = B.fr(q320, 0)[:, None] + o; I = samp(B.M[0], ib, pp)
    # residual relative to template contrast (zero-mean)
    Ic = I - I.mean(1, keepdim=True); T0 = samp(A.M[0], ia, A.fr(xa, 0)[:, None] + o); T0c = T0 - T0.mean(1, keepdim=True)
    rel = (Ic - T0c).pow(2).sum((1, 2)).sqrt() / (T0c.pow(2).sum((1, 2)).sqrt() + 1e-6)
    ok &= (q320 - q0).norm(dim=1) < maxdisp
    return q320, ok, rel
def gt_proj(fl, k, X, j):
    """world pts X (n,3) double; frame idx j (n,) -> uv (n,2), z"""
    Rj = fl['R'][j]; pj = fl['p'][j]; Xc = torch.einsum('nji,nj->ni', Rj, X - pj); uv = (fl['K'] @ Xc.T).T
    return uv[:, :2] / uv[:, 2:3].clamp(min=1e-6), Xc[:, 2]
def seed_world(fl, kid, uv, Z):
    K = fl['K']; ray = torch.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], torch.ones_like(uv[:, 0])], 1) * Z[:, None]
    return torch.einsum('nij,nj->ni', fl['R'][kid], ray) + fl['p'][kid]
def build_maps(fl, mode, enc=None):
    G = fl['G'].float().div(255).unsqueeze(-1)  # N,240,320,1
    if mode == 'I320': return Maps(G, 1, 0.0, 2)
    G160 = Fn.avg_pool2d(G.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1).contiguous()
    if mode == 'I160': return Maps(G160, 2, 0.5, 2)
    out = []
    with torch.no_grad():
        for i in range(0, G.shape[0], 100): out.append(enc(G[i:i + 100].permute(0, 3, 1, 2)).permute(0, 2, 3, 1))
    return Maps(torch.cat(out).contiguous(), 2, 0.0, 2)
