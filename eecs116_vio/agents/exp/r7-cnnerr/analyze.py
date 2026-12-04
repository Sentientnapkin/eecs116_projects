"""Run the friend's depth CNN on rendered-GT frames and decompose its log-depth error.
    python analyze.py GT_DIR FLIGHTS.txt OUT.json
GT_DIR holds render_gt.py outputs (<id>.npz). Per flight: 20 frames, the stored (blurred) frame is the CNN input.
Two pixel sets:
  dense : every 48x64 output cell, GT = median of the native 10x10 block (cells with <80% valid GT dropped)
  feat  : up to 100 Shi-Tomasi corners per native frame (minDistance 15), GT = native depth at the corner pixel,
          prediction = bilinear sample of metric depth on the 48x64 grid.
e = log(pred/gt) is split into episode median, frame median - episode median, and per-pixel residual."""
import json, sys, os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')  # torch+numpy OpenMP clash on this Windows install
import numpy as np, cv2, torch
torch.set_num_threads(2); cv2.setNumThreads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'cnn'))
from model import build_model

net = build_model(torch).eval()
net.load_state_dict(torch.load(os.path.join(HERE, 'cnn', 'depth_cnn_epoch95.pt'), map_location='cpu', weights_only=True)['model'], strict=True)

gt_dir, flist, out = sys.argv[1], sys.argv[2], sys.argv[3]
ids = [l.strip() for l in open(flist) if l.strip() and not l.startswith('#')]


def cnn_input(gray, K, W, H):
    s_x, s_y = 128 / W, 96 / H
    fx, fy = K[0, 0] * s_x, K[1, 1] * s_y
    cx, cy = (K[0, 2] + .5) * s_x - .5, (K[1, 2] + .5) * s_y - .5
    u, v = np.meshgrid(np.arange(128, dtype=np.float32), np.arange(96, dtype=np.float32))
    g = np.stack([cv2.resize(x, (128, 96), interpolation=cv2.INTER_AREA) for x in gray]).astype(np.float32) / 255.
    n = len(gray)
    x = np.stack([g, np.broadcast_to((u - cx) / fx, (n, 96, 128)), np.broadcast_to((v - cy) / fy, (n, 96, 128))], 1)
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


def bilinear(img, x, y):
    h, w = img.shape
    x = np.clip(x, 0, w - 1); y = np.clip(y, 0, h - 1)
    x0 = np.floor(x).astype(int).clip(0, w - 2); y0 = np.floor(y).astype(int).clip(0, h - 2)
    ax, ay = x - x0, y - y0
    return (img[y0, x0] * (1 - ax) * (1 - ay) + img[y0, x0 + 1] * ax * (1 - ay)
            + img[y0 + 1, x0] * (1 - ax) * ay + img[y0 + 1, x0 + 1] * ax * ay)


recs = {}
for fid in ids:
    p = os.path.join(gt_dir, fid + '.npz')
    if not os.path.exists(p):
        print('missing', fid); continue
    z = np.load(p)
    gray, dep, K, W, H = z['gray'], z['depth'], z['K'], int(z['W']), int(z['H'])
    with torch.inference_mode():
        logp = net(cnn_input(gray, K, W, H)).numpy()          # (20,48,64)
    bx, by = W // 64, H // 48
    dense_e, feat_e, featfg_e = [], [], []
    for k in range(len(gray)):
        d = dep[k].astype(np.float64)
        val = np.isfinite(d) & (d > 0)
        ld = np.where(val, np.log(np.where(val, d, 1)), np.nan).reshape(48, by, 64, bx).transpose(0, 2, 1, 3).reshape(48, 64, -1)
        frac = np.isfinite(ld).mean(-1)
        with np.errstate(all='ignore'):
            gcell = np.nanmedian(ld, -1)
        m = frac >= 0.8
        dense_e.append((logp[k][m] - gcell[m]).astype(np.float32))
        c = cv2.goodFeaturesToTrack(gray[k], maxCorners=100, qualityLevel=0.01, minDistance=15)
        if c is None:
            feat_e.append(np.zeros(0, np.float32)); featfg_e.append(np.zeros(0, np.float32)); continue
        c = c.reshape(-1, 2)
        ui, vi = np.rint(c[:, 0]).astype(int).clip(0, W - 1), np.rint(c[:, 1]).astype(int).clip(0, H - 1)
        gd = d[vi, ui]; ok = np.isfinite(gd) & (gd > 0)
        xo, yo = (c[:, 0] + .5) * 64 / W - .5, (c[:, 1] + .5) * 48 / H - .5
        pd = bilinear(np.exp(logp[k].astype(np.float64)), xo, yo)
        feat_e.append(np.log(pd[ok] / gd[ok]).astype(np.float32))
        # foreground variant: GT = nearest valid depth in the 5x5 native window (corners sit on occlusion edges)
        dm = cv2.erode(np.where(val, d, 1e6).astype(np.float32), np.ones((5, 5), np.uint8))[vi, ui]
        okf = dm < 1e5
        featfg_e.append(np.log(pd[okf] / dm[okf]).astype(np.float32))
    recs[fid] = dict(scene=fid.split('-')[1], dense=dense_e, feat=feat_e, featfg=featfg_e)
    print(fid, 'dense med %.3f  feat med %.3f  featfg med %.3f  nfeat %d' % (np.median(np.concatenate(dense_e)),
          np.median(np.concatenate(feat_e)), np.median(np.concatenate(featfg_e)), sum(len(x) for x in feat_e)), flush=True)


def rsig(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float('nan')


def decompose(sel, kind):
    ep_med, fr_dev, resid, ar_raw, ar_fr, ar_ep, n = [], [], [], [], [], [], 0
    lag_a, lag_b = [], []
    for fid in sel:
        es = [e for e in recs[fid][kind] if len(e) >= 5]
        if not es: continue
        allv = np.concatenate(es); me = float(np.median(allv)); ep_med.append(me)
        mfs = np.array([np.median(e) for e in es]) - me; lag_a += list(mfs[:-1]); lag_b += list(mfs[1:])
        for e in es:
            mf = float(np.median(e)); fr_dev.append(mf - me); r = e - mf; resid.append(r)
            ar_raw.append(np.abs(np.exp(e) - 1))           # abs-rel |pred-gt|/gt
            ar_fr.append(np.abs(np.exp(r) - 1)); ar_ep.append(np.abs(np.exp(e - me) - 1))
    ep_med, fr_dev, resid = np.array(ep_med), np.array(fr_dev), np.concatenate(resid)
    s = rsig(resid)
    return dict(n_eps=len(ep_med), n_px=int(len(resid)),
                ep_med_mean=float(ep_med.mean()), ep_med_std=float(ep_med.std(ddof=1)) if len(ep_med) > 1 else float('nan'),
                ep_med_rms=float(np.sqrt((ep_med ** 2).mean())), ep_med_rsig=rsig(ep_med),
                fr_dev_std=float(fr_dev.std()), fr_dev_rsig=rsig(fr_dev), fr_dev_rms=float(np.sqrt((fr_dev ** 2).mean())),
                fr_dev_lag1=float(np.corrcoef(lag_a, lag_b)[0, 1]),
                resid_rsig=s, resid_std=float(resid.std()), outlier_3sig=float((np.abs(resid) > 3 * s).mean()),
                outlier_abs_0p3=float((np.abs(resid) > 0.3).mean()),
                absrel_raw=float(np.concatenate(ar_raw).mean()), absrel_epcorr=float(np.concatenate(ar_ep).mean()),
                absrel_frcorr=float(np.concatenate(ar_fr).mean()),
                ep_meds={f: round(float(np.median(np.concatenate(recs[f][kind]))), 4) for f in sel})


res = {}
for kind in ('dense', 'feat', 'featfg'):
    res[kind] = {'all': decompose(list(recs), kind)}
    for sc in ('ro', 'wa', 'fo'):
        sel = [f for f in recs if recs[f]['scene'] == sc]
        if sel: res[kind][sc] = decompose(sel, kind)
json.dump(res, open(out, 'w'), indent=1)
keys = ['n_eps', 'n_px', 'ep_med_mean', 'ep_med_std', 'ep_med_rms', 'fr_dev_std', 'fr_dev_rsig', 'fr_dev_lag1', 'resid_rsig', 'resid_std',
        'outlier_3sig', 'outlier_abs_0p3', 'absrel_raw', 'absrel_epcorr', 'absrel_frcorr']
for kind in res:
    print('==', kind)
    print('%-16s' % 'metric' + ''.join('%10s' % g for g in res[kind]))
    for k in keys:
        print('%-16s' % k + ''.join('%10.4g' % res[kind][g][k] for g in res[kind]))
