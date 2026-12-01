#!/usr/bin/env python3
"""Evaluate checkpoints on the multi-environment val90 panel (Room/Forest/Warehouse).

Reports:
1) Offline multi-horizon displacement errors (0.25s..20s) overall and per-environment
   against ZERO (Production VIO pre-A2) and CV.
2) Pre-A2 60s open-loop trajectory RMSE overall and per-environment.
"""
import argparse
import collections
import inspect
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / 'learning'))
sys.path.insert(0, str(HERE))

from core import FlightDataset, contiguous, error_ref, horizon_errors
from eval_val16 import load_model

HORIZONS = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)


def eval_subset(model, rows, stats, device='cpu'):
    paths = []
    for r in rows:
        fid = r['id']
        p = BASE / 'dataset/shards_v2/val90' / f'{fid}.npz'
        tp = BASE / 'dataset/track_shards_v2/val90' / f'{fid}.npz'
        paths.append((r, p, tp))

    # Build temporary per-flight merged arrays in memory for open-loop & horizon metrics.
    mean = np.asarray(stats['mean'], dtype=np.float64)
    std = np.asarray(stats['std'], dtype=np.float64)
    h_errs = {str(h): [] for h in HORIZONS}
    open_loop_ates = []
    params = inspect.signature(model.forward).parameters

    for r, p, tp in paths:
        with np.load(p, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        if tp.is_file():
            with np.load(tp, allow_pickle=False) as tz:
                np.testing.assert_array_equal(d['endpoint_ns'], tz['endpoint_ns'])
                d['tracks'] = tz['tracks']
                d['track_mask'] = tz['track_mask']
        x = d['global_features']
        gm = (d['global_mask'].astype(bool) if 'global_mask' in d else np.isfinite(x)) & np.isfinite(x)
        gf = np.where(gm, (x - mean) / std, 0.0).astype(np.float32)
        reset = np.zeros(len(d['anchor_ns']), dtype=bool)
        reset[0] = True
        if len(reset) > 1:
            reset[1:] = ~contiguous(d['anchor_ns'], d['endpoint_ns'])

        batch = {
            'anchor_ns': torch.from_numpy(d['anchor_ns']).unsqueeze(0).to(device),
            'endpoint_ns': torch.from_numpy(d['endpoint_ns']).unsqueeze(0).to(device),
            'global_features': torch.from_numpy(gf).unsqueeze(0).to(device),
            'global_mask': torch.from_numpy(gm).unsqueeze(0).to(device),
            'prior_body_m': torch.from_numpy(d['prior_body_m'].astype(np.float32)).unsqueeze(0).to(device),
            'prior_mask': torch.from_numpy(d['prior_mask']).unsqueeze(0).to(device),
            'R_anchor_to_ref': torch.from_numpy(d['R_anchor_to_ref']).unsqueeze(0).to(device),
            'gt_delta_ref_m': torch.from_numpy(d['gt_delta_ref_m']).unsqueeze(0).to(device),
            'reset_mask': torch.from_numpy(reset).unsqueeze(0).to(device),
        }
        if 'images' in d:
            batch['images'] = torch.from_numpy(d['images']).unsqueeze(0).to(device)
        if 'tracks' in d:
            batch['tracks'] = torch.from_numpy(d['tracks']).unsqueeze(0).to(device)
            batch['track_mask'] = torch.from_numpy(d['track_mask']).unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(**{k: v for k, v in batch.items() if k in params})
            res = out[0] if isinstance(out, tuple) else out
        err = error_ref(batch, res)
        for h in HORIZONS:
            v = horizon_errors(batch, err, h)
            if len(v):
                h_errs[str(h)].extend(torch.linalg.vector_norm(v, dim=-1).cpu().tolist())

        res_np = res.squeeze(0).cpu().numpy()
        gt_traj = np.cumsum(d['gt_delta_ref_m'], axis=0)
        pred_ref = np.einsum('nij,nj->ni', d['R_anchor_to_ref'], d['prior_body_m'][:, 0, :] + res_np)
        pred_traj = np.cumsum(pred_ref, axis=0)
        open_loop_ates.append(float(np.sqrt(np.mean(np.sum((pred_traj - gt_traj) ** 2, axis=1)))))

    return {
        'flights': len(paths),
        'horizons': {h: (float(np.mean(v)) if v else None) for h, v in h_errs.items()},
        'open_loop_ate_mean_m': float(np.mean(open_loop_ates)),
        'open_loop_ate_median_m': float(np.median(open_loop_ates)),
        'open_loop_ates': open_loop_ates,
    }


class ZeroModel(torch.nn.Module):
    def forward(self, prior_body_m):
        return torch.zeros_like(prior_body_m[..., 0, :])


class CVModel(torch.nn.Module):
    def forward(self, prior_body_m, prior_mask):
        return (prior_body_m[..., 1, :] - prior_body_m[..., 0, :]) * prior_mask[..., 1:2].to(prior_body_m.dtype)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('checkpoints', nargs='*', type=Path)
    p.add_argument('--out', type=Path)
    args = p.parse_args()

    m = json.loads((BASE / 'dataset/val90_manifest.json').read_text())
    rows = m['val']
    by_env = collections.defaultdict(list)
    for r in rows:
        by_env[r['environment']].append(r)

    # Use training stats from pilot768 for Zero/CV dummy normalization.
    p768_stats = torch.load(BASE / 'pilot_runs_v2/pilot768/mlp/checkpoint.pt', map_location='cpu', weights_only=False)['stats']

    models = [('ZERO (Prod pre-A2)', ZeroModel(), p768_stats), ('CONST VEL', CVModel(), p768_stats)]
    for cp in args.checkpoints:
        ck, mod = load_model(cp)
        label = f"{cp.parent.parent.name}/{cp.parent.name}"
        models.append((label, mod, ck['stats']))

    report = {}
    for name, mod, stats in models:
        all_res = eval_subset(mod, rows, stats)
        env_res = {env: eval_subset(mod, erows, stats) for env, erows in sorted(by_env.items())}
        report[name] = {'all': {k: v for k, v in all_res.items() if k != 'open_loop_ates'},
                        'env': {e: {k: v for k, v in er.items() if k != 'open_loop_ates'} for e, er in env_res.items()}}
        h = all_res['horizons']
        print(f"{name:32s} | ALL 0.25={h['0.25']:.4f} 1s={h['1.0']:.4f} 5s={h['5.0']:.4f} 10s={h['10.0']:.4f} 20s={h['20.0']:.4f} | OL60s={all_res['open_loop_ate_mean_m']:.4f} "
              f"(R={env_res['room']['open_loop_ate_mean_m']:.3f} F={env_res['forest']['open_loop_ate_mean_m']:.3f} W={env_res['warehouse']['open_loop_ate_mean_m']:.3f})", flush=True)
        for env, er in env_res.items():
            eh = er['horizons']
            print(f"    {env:10s}: 0.25={eh['0.25']:.4f} 1s={eh['1.0']:.4f} 5s={eh['5.0']:.4f} 10s={eh['10.0']:.4f} 20s={eh['20.0']:.4f} OL60s={er['open_loop_ate_mean_m']:.4f}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
