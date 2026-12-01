#!/usr/bin/env python3
"""Evaluate a trained residual checkpoint via causal output-only replay on the 16 validation flights."""
import argparse
import importlib.util
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / 'learning'))
from core import contiguous
from output_replay import rotation


def load_model(checkpoint_path):
    ck = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    args = ck['args']
    model_file = Path(args['model_file'])
    if not model_file.is_absolute():
        model_file = (BASE.parents[1] / model_file).resolve()
    spec = importlib.util.spec_from_file_location('eval_model', model_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kind = ck['kind']
    sd = ck['model']
    dim = len(ck['stats']['mean'])
    track_dim = int(sd['track_net.0.weight'].shape[1]) if 'track_net.0.weight' in sd else 0
    unc = any(k.startswith('log_scale_head.') for k in sd)
    kw = {'predict_uncertainty': True} if unc else {}
    if kind in ('set', 'gru', 'tcn') and args.get('max_residual_m') is not None:
        kw['max_residual_m'] = float(args['max_residual_m'])
    if kind == 'set' and args.get('pool_max'):
        kw['pool_max'] = True
    if kind in ('set', 'gru', 'tcn', 'image'):
        model = mod.build_model(
            kind, dim,
            track_dim=track_dim,
            track_budget=int(args.get('track_budget', 16)),
            hidden_dim=int(args.get('hidden_dim', 32)),
            **kw,
        )
    else:
        if kind == 'mlp':
            kw['hidden'] = int(args.get('hidden_dim', 64))
            if args.get('max_residual_m') is not None: kw['max_residual_m'] = float(args['max_residual_m'])
        if kind == 'mixture':
            if args.get('per_axis'):
                kw['per_axis'] = True
            if args.get('max_residual_m') is not None:
                kw['max_residual_m'] = float(args['max_residual_m'])
        model = mod.build_model(kind, dim, **kw)
    model.load_state_dict(sd)
    model.eval()
    return ck, model


def replay_flight(fid, shard_path, track_path, ck, model, alpha=1.0):
    stats = ck['stats']
    mean = np.asarray(stats['mean'], dtype=np.float64)
    std = np.asarray(stats['std'], dtype=np.float64)
    with np.load(shard_path, allow_pickle=False) as z:
        anchor_ns = z['anchor_ns']
        endpoint_ns = z['endpoint_ns']
        x = z['global_features']
        gm = z['global_mask'].astype(bool) if 'global_mask' in z else np.isfinite(x)
        gm = gm & np.isfinite(x)
        gf = np.where(gm, (x - mean) / std, 0.0).astype(np.float32)
        priors = z['prior_body_m'].astype(np.float32)
        pm = z['prior_mask']
        images = z['images'] if 'images' in z else None

    reset_mask = np.zeros(len(anchor_ns), dtype=bool)
    reset_mask[0] = True
    if len(anchor_ns) > 1:
        reset_mask[1:] = ~contiguous(anchor_ns, endpoint_ns)

    batch = {
        'global_features': torch.from_numpy(gf).unsqueeze(0),
        'global_mask': torch.from_numpy(gm).unsqueeze(0),
        'prior_body_m': torch.from_numpy(priors).unsqueeze(0),
        'prior_mask': torch.from_numpy(pm).unsqueeze(0),
        'reset_mask': torch.from_numpy(reset_mask).unsqueeze(0),
    }
    if images is not None:
        batch['images'] = torch.from_numpy(images).unsqueeze(0)
    if track_path is not None and track_path.is_file():
        with np.load(track_path, allow_pickle=False) as tz:
            np.testing.assert_array_equal(endpoint_ns, tz['endpoint_ns'])
            batch['tracks'] = torch.from_numpy(tz['tracks']).unsqueeze(0)
            batch['track_mask'] = torch.from_numpy(tz['track_mask']).unsqueeze(0)

    import inspect
    params = inspect.signature(model.forward).parameters
    fwd_args = {k: v for k, v in batch.items() if k in params}
    with torch.no_grad():
        out = model(**fwd_args)
        pred = out[0] if isinstance(out, tuple) else out
    res_body = pred.squeeze(0).numpy()

    est = np.loadtxt(next((BASE / 'dataset/runs/capture-c507e6b3' / fid / 'report/logs').glob('*/estimate.tum')))
    with zipfile.ZipFile(BASE / 'dataset/pool' / f'{fid}.zip') as zf:
        ep = json.loads(zf.read(f'{fid}/episode.json'))
        gt = np.loadtxt(io.BytesIO(zf.read(f'{fid}/mav0/state_groundtruth_estimate0/data.csv')), delimiter=',', comments='#')
    T = np.asarray(ep['config']['imu']['T_imu_cam']).reshape(4, 4)
    assert np.linalg.norm(T[:3, 3]) < 1e-12
    orient = rotation(est[:, 4:8])
    delta = np.zeros_like(est[:, 1:4])
    previous = -1
    for i in range(len(anchor_ns)):
        ta = anchor_ns[i] * 1e-9
        tb = endpoint_ns[i] * 1e-9
        ia = int(np.argmin(np.abs(est[:, 0] - ta)))
        ib = int(np.argmin(np.abs(est[:, 0] - tb)))
        assert abs(est[ia, 0] - ta) < 1e-6 and abs(est[ib, 0] - tb) < 1e-6
        assert ia >= previous and ib > ia
        delta[ib] += alpha * (orient[ia] @ T[:3, :3].T @ res_body[i])
        previous = ib
    corrected = est[:, 1:4] + np.cumsum(delta, axis=0)
    t_gt = gt[:, 0] * 1e-9
    assert est[0, 0] >= t_gt[0] and est[-1, 0] <= t_gt[-1]
    g = np.stack([np.interp(est[:, 0], t_gt, gt[:, k]) for k in (1, 2, 3)], axis=1)
    grot = rotation(gt[[int(np.argmin(np.abs(t_gt - est[0, 0])))]][:, [5, 6, 7, 4]])[0]
    ref = (g - g[0]) @ grot @ T[:3, :3]
    rmse = lambda x: float(np.sqrt(np.mean(np.sum((x - ref) ** 2, axis=1))))
    return {
        'flight': fid,
        'asset': f"{ep['meta']['flight']['catalog']}:{ep['meta']['flight']['scene']}",
        'base_ate_m': rmse(est[:, 1:4]),
        'corrected_ate_m': rmse(corrected),
        'mean_residual_norm_m': float(np.linalg.norm(res_body, axis=1).mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('checkpoints', nargs='+', type=Path)
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--out', type=Path)
    args = p.parse_args()

    manifest = json.loads((BASE / 'dataset/manifest.json').read_text())
    val_rows = manifest['val']
    summary = {}
    for cp in args.checkpoints:
        ck, model = load_model(cp)
        rows = []
        for r in val_rows:
            fid = r['id']
            shard = BASE / 'dataset/shards_v2/val' / f'{fid}.npz'
            track = BASE / 'dataset/track_shards_v2/val' / f'{fid}.npz'
            rows.append(replay_flight(fid, shard, track, ck, model, alpha=args.alpha))
        base_m = [x['base_ate_m'] for x in rows]
        corr_m = [x['corrected_ate_m'] for x in rows]
        improved = sum(1 for x in rows if x['corrected_ate_m'] < x['base_ate_m'])
        summary[str(cp)] = {
            'kind': ck['kind'],
            'epoch': ck['epoch'],
            'alpha': args.alpha,
            'flights': len(rows),
            'base_mean_ate_m': float(np.mean(base_m)),
            'corrected_mean_ate_m': float(np.mean(corr_m)),
            'base_median_ate_m': float(np.median(base_m)),
            'corrected_median_ate_m': float(np.median(corr_m)),
            'improved_count': improved,
            'mean_residual_norm_m': float(np.mean([x['mean_residual_norm_m'] for x in rows])),
            'rows': rows,
        }
        print(f"{cp.parent.name}/{cp.name} ({ck['kind']} ep{ck['epoch']}): base={np.mean(base_m):.4f}m -> corr={np.mean(corr_m):.4f}m (median {np.median(base_m):.4f} -> {np.median(corr_m):.4f}, improved {improved}/{len(rows)})")
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
