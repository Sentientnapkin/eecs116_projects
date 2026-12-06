"""Causal per-flight sequences, training-only normalization, and reference-frame losses."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

HORIZONS = (.25, .5, 1., 2., 5., 10.)

def contiguous(a, b):
    # Exact exposure identity is the only safe evidence that increments meet.
    return a[1:] == b[:-1]

def train_stats(paths):
    total = count = square = None
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            x = z['global_features'].astype(np.float64)
            m = z['global_mask'].astype(bool) if 'global_mask' in z else np.isfinite(x)
            m &= np.isfinite(x)
            v = np.where(m, x, 0)
            n, s, q = m.sum(0), v.sum(0), (v*v).sum(0)
            count, total, square = (n,s,q) if count is None else (count+n,total+s,square+q)
    if count is None: raise ValueError('no training shards')
    mean = total / np.maximum(count,1)
    std = np.sqrt(np.maximum(square / np.maximum(count,1) - mean**2, 1e-12))
    return {'mean': mean.tolist(), 'std': std.tolist(), 'count': count.tolist()}

class FlightDataset(Dataset):
    def __init__(self, paths, stats, length=80, stride=None, track_root=None):
        self.paths, self.stats, self.length = list(paths), stats, length
        self.track_root = Path(track_root) if track_root else None
        self.windows = []
        stride = stride or length
        for p in self.paths:
            with np.load(p, allow_pickle=False) as z:
                a,b = z['anchor_ns'], z['endpoint_ns']
                if np.any(b <= a): raise ValueError(f'invalid interval: {p}')
                breaks = np.flatnonzero(~contiguous(a,b)) + 1
                bounds = np.r_[0, breaks, len(a)]
                for start,end in zip(bounds[:-1],bounds[1:]):
                    for i in range(start,end-length+1,stride): self.windows.append((p,i,i+length))
        if not self.windows: raise ValueError('no contiguous sequences of requested length')
    def __len__(self): return len(self.windows)
    def __getitem__(self, idx):
        p,i,j = self.windows[idx]
        with np.load(p, allow_pickle=False) as z:
            out = {k: z[k][i:j].copy() for k in ('anchor_ns','endpoint_ns','global_features','prior_body_m','prior_mask','R_anchor_to_ref','gt_delta_ref_m')}
            for k in ('global_mask','tracks','track_mask','images'):
                if k in z: out[k] = z[k][i:j].copy()
        if self.track_root is not None:
            tp = self.track_root / Path(p).parent.name / Path(p).name
            with np.load(tp, allow_pickle=False) as tr:
                np.testing.assert_array_equal(out['endpoint_ns'], tr['endpoint_ns'][i:j])
                out['tracks'] = tr['tracks'][i:j].copy(); out['track_mask'] = tr['track_mask'][i:j].copy()
        x = out['global_features']; mask = out.get('global_mask', np.isfinite(x)).astype(bool) & np.isfinite(x)
        out['global_features'] = np.where(mask,(x-np.asarray(self.stats['mean']))/np.asarray(self.stats['std']),0).astype(np.float32)
        out['global_mask'] = mask
        out['reset_mask'] = np.zeros(j-i, dtype=bool); out['reset_mask'][0] = True
        return {k: torch.from_numpy(v) for k,v in out.items()}

def error_ref(batch, residual):
    body = batch['prior_body_m'][...,0,:] + residual
    return torch.matmul(batch['R_anchor_to_ref'], body.unsqueeze(-1)).squeeze(-1) - batch['gt_delta_ref_m']

def horizon_errors(batch, errors, horizon, tolerance=.15):
    """Nonoverlapping windows aligned to first anchor; actual timestamps gate sums."""
    rows=[]
    for b in range(errors.shape[0]):
        a=batch['anchor_ns'][b]; e=batch['endpoint_ns'][b]; n=len(a); i=0
        while i<n:
            target = a[i] + int(horizon*1e9)
            j = int(torch.searchsorted(e, target).item())
            if j>=n: break
            if abs(int(e[j].item())-int(target.item())) <= horizon*1e9*tolerance and (j==i or bool(torch.all(a[i+1:j+1] == e[i:j]))):
                rows.append(errors[b,i:j+1].sum(0)); i=j+1
            else: i+=1
    return torch.stack(rows) if rows else errors.new_empty((0,3))

def multihorizon_loss(batch, residual, horizons=HORIZONS, bias_weight=0.0, horizon_scales=None):
    err=error_ref(batch,residual); losses={}
    for h in horizons:
        v=horizon_errors(batch,err,h)
        if len(v):
            # Scale as sqrt(time) so a random-walk baseline has comparable terms.
            losses[str(h)] = torch.nn.functional.smooth_l1_loss(v / (horizon_scales[str(h)] if horizon_scales else max(h/.25,1)**.5), torch.zeros_like(v), beta=.05)
    if not losses: raise ValueError('no valid horizon windows')
    total = torch.stack(list(losses.values())).mean()
    if bias_weight > 0:
        seq_bias = err.sum(dim=1) / max(err.shape[1], 1)**.5
        bias_loss = torch.nn.functional.smooth_l1_loss(seq_bias, torch.zeros_like(seq_bias), beta=.05)
        losses['bias'] = bias_loss
        total = total + float(bias_weight) * bias_loss
    return total, losses
