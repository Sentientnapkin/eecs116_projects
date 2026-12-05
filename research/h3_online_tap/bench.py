"""bench.py TRACKER SETNAME OUT [dev]  trackers: klt | trackon_r | trackon2 | alltracker | alltracker_tiny
Strictly causal: each anchor run feeds frames k..k+H in order; output for frame t uses frames <= t only.
Saves per-flight raw arrays: pos(n,H+1,2) vis(n,H+1) gt(n,H+1,2) gz(n,H+1) kid sc ; scoring is offline (summ.py)."""
import sys, os, glob, json, time, numpy as np, torch, cv2
sys.path.insert(0, '/data/backups/rganapa/Sebastian/eecs116_projects/research/e2_embed_track')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shim'))
from e2lib import load_flight, gt_proj, seed_world, Maps, klt
CK = '/data/backups/rganapa/Sebastian/tmp/k1cache/'
H = 100
FS = int(os.environ.get('FS', 1)); HS = H // FS  # frame step (FS=5 -> 4 Hz); HS = steps in 5 s
tn, setname, out = sys.argv[1:4]; dev = torch.device(sys.argv[4] if len(sys.argv) > 4 else 'cuda:0')
HD = os.path.dirname(os.path.abspath(__file__))
NA = int(os.environ.get('NA', 12)); NS = int(os.environ.get('NS', 50)); STRIDE = int(os.environ.get('ASTRIDE', 100)); MAXF = int(os.environ.get('MAXF', 999))
os.makedirs(out, exist_ok=True)

class KLT:
    name = 'klt'
    def __init__(s): pass
    @torch.no_grad()
    def track(s, fl, k, uv0, Gf):
        n = uv0.shape[0]; Kd = fl['K']; Ki = torch.linalg.inv(Kd); maps = Maps(Gf, 1, 0.0, 2)
        x = uv0.float().clone(); alive = torch.ones(n, dtype=torch.bool, device=dev)
        P = torch.zeros(n, HS + 1, 2, device=dev); V = torch.zeros(n, HS + 1, device=dev); P[:, 0] = x; V[:, 0] = 1
        for st in range(1, HS + 1):
            t = k + st * FS; Rrel = fl['R'][t].transpose(0, 1) @ fl['R'][t - FS]
            xh = torch.cat([x.double(), torch.ones(n, 1, device=dev, dtype=torch.double)], 1); d2 = xh @ (Kd @ Rrel @ Ki).T; pred = (d2[:, :2] / d2[:, 2:3]).float()
            tt = torch.full((n,), t, device=dev, dtype=torch.long)
            q, ok, rel = klt(maps, tt - FS, x, maps, tt, pred, maxdisp=8.0 * FS); ok &= rel < 0.6
            ok &= (q[:, 0] > 8) & (q[:, 0] < 311) & (q[:, 1] > 8) & (q[:, 1] < 231)
            alive &= ok; x = torch.where(alive[:, None], q, x); P[:, st] = x; V[:, st] = alive.float()
        return P.cpu().numpy(), V.cpu().numpy()

class TrackOn:
    def __init__(s, ck, name):
        sys.path.insert(0, os.path.join(HD, 'track_on'))
        from model.trackon_predictor import Predictor
        s.name = name; s.m = Predictor(None, checkpoint_path=ck, support_grid_size=int(os.environ.get('SUPG', 20))).to(dev).eval()
        s.params = sum(p.numel() for p in s.m.model.parameters())
    @torch.no_grad()
    def track(s, fl, k, uv0, Gf):
        n = uv0.shape[0]; P = np.zeros((n, HS + 1, 2), np.float32); V = np.zeros((n, HS + 1), np.float32)
        m = s.m; m.reset(); extra = None
        from utils.coord_utils import get_points_on_a_grid
        for st in range(HS + 1):
            fr = fl['G'][k + st * FS].float().unsqueeze(0).repeat(3, 1, 1)[None]  # (1,3,240,320) gray->RGB, 0..255
            nq = None
            if st == 0:
                fr = fr; g = get_points_on_a_grid(m.support_grid_size, (240, 320), dev).squeeze(0) if m.support_grid_size > 0 else uv0[:0]
                nq = torch.cat([uv0.float(), g.float()], 0)
            p, v = m.forward_frame(fr, new_queries=nq)
            P[:, st] = p[:n].cpu().numpy(); V[:, st] = v[:n].float().cpu().numpy()
        return P, V

class AllT:
    def __init__(s, tiny):
        sys.path.insert(0, os.path.join(HD, 'alltracker'))
        from nets.alltracker import Net
        s.name = 'alltracker_tiny' if tiny else 'alltracker'; s.S = int(os.environ.get('WIN', 16)); s.iters = int(os.environ.get('ITERS', 4))
        s.m = Net(s.S, use_basicencoder=True, no_split=True) if tiny else Net(s.S)
        sd = torch.load(os.path.join(HD, 'w', 'alltracker_alltracker_tiny.pth' if tiny else 'alltracker_alltracker.pth'), map_location='cpu'); sd = sd.get('model', sd)
        print(s.m.load_state_dict(sd, strict=True)); s.m = s.m.to(dev).eval(); s.params = sum(p.numel() for p in s.m.parameters())
        s.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); s.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    @torch.no_grad()
    def track(s, fl, k, uv0, Gf):
        m = s.m; S = s.S; n = uv0.shape[0]; Hh, Ww = 240, 320
        imgs = fl['G'][k:k + H + 1:FS].float().unsqueeze(1).repeat(1, 3, 1, 1) / 255.0; imgs = (imgs - s.mean) / s.std  # (T,3,H,W)
        fm = []  # fmaps per frame (computed once, strictly in order)
        P = np.zeros((n, HS + 1, 2), np.float32); V = np.zeros((n, HS + 1), np.float32); P[:, 0] = uv0.cpu().numpy(); V[:, 0] = 1
        C = m.dim if m.no_split else m.dim * 2
        grid = torch.stack([uv0[:, 0], uv0[:, 1]], 1).float()
        gx = (grid[:, 0] / (Ww - 1) * 2 - 1); gy = (grid[:, 1] / (Hh - 1) * 2 - 1)
        flows8 = None; vis8 = None
        for t in range(HS + 1):
            fm.append(m.get_fmaps(imgs[t:t + 1], 1, 1, None, False).reshape(1, C, Hh // 8, Ww // 8))
            if t == 0: continue
            lo = max(0, t - S + 1); idx = list(range(lo, t + 1)); Sw = len(idx)
            f2 = torch.stack([fm[i][0] for i in idx])[None]
            if flows8 is None: fl8 = torch.zeros(Sw, 2, Hh // 8, Ww // 8, device=dev); vc8 = torch.zeros_like(fl8)
            else:  # shift carried state by one frame; new slot copies the newest carried value
                fl8 = torch.cat([flows8[-(Sw - 1):] if Sw > 1 else flows8[:0], flows8[-1:]], 0)[-Sw:] if Sw <= flows8.shape[0] else torch.cat([flows8, flows8[-1:]], 0)
                vc8 = torch.cat([vis8[-(Sw - 1):] if Sw > 1 else vis8[:0], vis8[-1:]], 0)[-Sw:] if Sw <= vis8.shape[0] else torch.cat([vis8, vis8[-1:]], 0)
            fp, vp, fl8, vc8, _ = m.forward_window(fm[0][0:1], f2, vc8.reshape(Sw, 2, Hh // 8, Ww // 8), iters=s.iters, flowfeat=None, flows8=fl8.reshape(Sw, 2, Hh // 8, Ww // 8), is_training=False)
            flows8 = fl8; vis8 = vc8
            fo = fp[-1].reshape(1, Sw, 2, Hh, Ww)[0, -1]; vo = torch.sigmoid(vp[-1].reshape(1, Sw, 2, Hh, Ww)[0, -1])  # newest frame t
            smp = torch.stack([gx, gy], 1)[None, :, None]
            fs = torch.nn.functional.grid_sample(fo[None], smp, align_corners=True)[0, :, :, 0].T  # (n,2) flow at anchor-frame location
            vs = torch.nn.functional.grid_sample(vo[None], smp, align_corners=True)[0, :, :, 0].T  # (n,2) (vis, conf)
            P[:, t] = (grid + fs).cpu().numpy(); V[:, t] = vs[:, 1].cpu().numpy() if os.environ.get('VISCH', '1') == '1' else vs[:, 0].cpu().numpy()
        return P, V

if tn == 'klt': T = KLT()
elif tn == 'trackon_r': T = TrackOn(HD + '/w/track_on_r_track_on_r.pt', tn)
elif tn == 'trackon2': T = TrackOn(HD + '/w/track_on2_trackon2_dinov3_checkpoint.pt', tn)
elif tn == 'alltracker': T = AllT(False)
elif tn == 'alltracker_tiny': T = AllT(True)
sets = json.load(open(HD + '/sets.json'))[setname]
tms = []
for name in sets[:MAXF]:
    of = f'{out}/{name}.npz'
    if os.path.exists(of): continue
    sp = [d for d in ['twin', 'val90ro', 'val90', 'p0b'] if os.path.exists(f'{CK}{d}/{name}.npz')][0]
    fl = load_flight(f'{CK}{sp}/{name}', dev); N = fl['G'].shape[0]; rng = np.random.RandomState(1)
    Gf = fl['G'].float().div(255).unsqueeze(-1); pts = fl['pts']; kid = fl['kid']
    ks = [k for k in np.unique(kid) if k % STRIDE == 0 and k + H < N and k > 0][:NA]
    G8 = fl['G'].cpu().numpy(); R_ = {}
    for k in ks:
        ii = np.where(kid == k)[0]
        if len(ii) > NS: ii = np.sort(rng.choice(ii, NS, replace=False))
        uv0 = torch.from_numpy(pts[ii, :2]).double().to(dev); Z = torch.from_numpy(pts[ii, 2]).double().to(dev)
        X = seed_world(fl, torch.full((len(ii),), int(k), device=dev, dtype=torch.long), uv0, Z)
        torch.cuda.synchronize(); t0 = time.time()
        Pp, Vv = T.track(fl, int(k), uv0.float() if tn != 'klt' else uv0, Gf); torch.cuda.synchronize(); tms.append((time.time() - t0) / (HS + 1))
        gt = []; gz = []
        for st in range(HS + 1):
            u, z = gt_proj(fl, None, X, torch.full((len(ii),), int(k) + st * FS, device=dev, dtype=torch.long)); gt.append(u.cpu().numpy()); gz.append(z.cpu().numpy())
        sc = np.array([cv2.cornerMinEigenVal(G8[k], 3)[int(round(pts[i, 1])), int(round(pts[i, 0]))] for i in ii])
        R_[int(k)] = dict(pos=Pp, vis=Vv, gt=np.stack(gt, 1), gz=np.stack(gz, 1), sc=sc)
    np.savez_compressed(of, **{f'{k}_{a}': v[a] for k, v in R_.items() for a in v}, ks=np.array(list(R_)))
    print(name, len(R_), 'anchors', 'ms/frame(per-anchor run) %.1f' % (1000 * np.mean(tms[-len(R_):])) if R_ else '', flush=True)
json.dump(dict(tracker=tn, ms_per_frame_run=1000 * float(np.mean(tms)) if tms else None, params=getattr(T, 'params', None), maxmem_gb=torch.cuda.max_memory_allocated(dev) / 1e9), open(out + '/meta.json', 'w'))
open(out + '/done', 'w').write('1')
