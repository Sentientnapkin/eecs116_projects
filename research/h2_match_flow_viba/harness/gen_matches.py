"""python gen_matches.py MODEL GPU [flight ids...]: cache pairwise matches (xa,xb,sc) for KF pairs (f-5L,f), L in LAGS, f%5==0.
Dense-flow models -> forward/backward consistency on a stride-8 grid; sc = 0.5 + fb_error(px) (lower = more reliable)."""
import sys, os, time, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['HF_HOME'] = '/data/backups/rganapa/Sebastian/tmp/hf'
from common import *
import torch
model_name, gpu = sys.argv[1], sys.argv[2]; fids = sys.argv[3:] or ALL
os.environ['CUDA_VISIBLE_DEVICES'] = gpu
LAGS = (1, 2, 3, 6); STEP = 5; STRIDE = 8; MAXM = 300; FB = 1.5
dev = 'cuda'
def load_model():
    if model_name == 'memfof':
        from memfof import MEMFOF
        m = MEMFOF.from_pretrained('egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH').eval().to(dev)
        def flows(A, B):   # A,B (N,3,H,W) float 0..255 ; returns fwd flow A->B (N,2,H,W)
            x = torch.stack([A, A, B], 1)
            with torch.inference_mode(): return m(x)['flow'][-1][:, 1]
        return m, flows
    if model_name.startswith('ufm'):
        from uniflowmatch.models.ufm import UniFlowMatchConfidence, UniFlowMatchClassificationRefinement
        m = (UniFlowMatchClassificationRefinement if 'refine' in model_name else UniFlowMatchConfidence).from_pretrained('infinity1096/UFM-' + ('Refine' if 'refine' in model_name else 'Base')).eval().to(dev)
        def flows(A, B):
            out = []
            with torch.inference_mode():
                for a, b in zip(A, B):
                    r = m.predict_correspondences_batched(source_image=a.permute(1, 2, 0).to(torch.uint8), target_image=b.permute(1, 2, 0).to(torch.uint8))
                    out.append(r.flow.flow_output[0])
            return torch.stack(out)
        return m, flows
    raise SystemExit('unknown model ' + model_name)
def sample(flow, x):  # flow (2,H,W), x (N,2) pixel -> flow at x (bilinear)
    H, W = flow.shape[1:]; g = torch.stack([x[:, 0] / (W - 1) * 2 - 1, x[:, 1] / (H - 1) * 2 - 1], 1)[None, None]
    return torch.nn.functional.grid_sample(flow[None], g, align_corners=True, padding_mode='border')[0, :, 0].T
def run(fid, flows, out):
    fl = Flight(fid); n = fl.n; ims = np.stack([fl.img(k) for k in range(n)]); H, W = ims.shape[1:]
    ys, xs = np.mgrid[STRIDE // 2:H:STRIDE, STRIDE // 2:W:STRIDE]; grid = torch.tensor(np.stack([xs.ravel(), ys.ravel()], 1), dtype=torch.float32, device=dev)
    pairs = [(f - STEP * L, f) for f in range(STEP, n, STEP) for L in LAGS if f - STEP * L >= 0]
    res = {}
    for i in range(0, len(pairs), 8):
        pb = pairs[i:i + 8]
        A = torch.tensor(np.stack([ims[a] for a, b in pb]), device=dev).float()[:, None].repeat(1, 3, 1, 1)
        B = torch.tensor(np.stack([ims[b] for a, b in pb]), device=dev).float()[:, None].repeat(1, 3, 1, 1)
        Fab = flows(A, B); Fba = flows(B, A)
        for j, (a, b) in enumerate(pb):
            f1 = sample(Fab[j], grid); xb = grid + f1; ok = (xb[:, 0] > 2) & (xb[:, 0] < W - 3) & (xb[:, 1] > 2) & (xb[:, 1] < H - 3)
            f2 = sample(Fba[j], xb.clamp(0, W - 1) if False else torch.stack([xb[:, 0].clamp(0, W - 1), xb[:, 1].clamp(0, H - 1)], 1)); e = (f1 + f2).norm(dim=1)
            ok &= e < FB; idx = torch.nonzero(ok)[:, 0]
            if len(idx) > MAXM: idx = idx[torch.argsort(e[idx])[:MAXM]]
            res[f'{a}_{b}'] = np.concatenate([grid[idx].cpu().numpy(), xb[idx].cpu().numpy(), (0.5 + e[idx]).cpu().numpy()[:, None]], 1).astype(np.float32)
    np.savez(out, **res)
if __name__ == '__main__':
    m, flows = load_model(); D = H2 + f'cache/{model_name}/'; os.makedirs(D, exist_ok=True)
    nparam = sum(p.numel() for p in m.parameters()); print(model_name, 'params', nparam, flush=True)
    for fid in fids:
        out = D + fid + '.npz'
        if os.path.exists(out): continue
        t = time.time(); run(fid, flows, out + '.tmp.npz'); os.rename(out + '.tmp.npz', out)
        print(fid, round(time.time() - t, 1), 's', 'gpu_mem_GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
