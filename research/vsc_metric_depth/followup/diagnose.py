#!/usr/bin/env python3
"""Post-process completed trajectories in the simulator gravity frame."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from run import ARMS, HERE, ROOT, WORK, SensorEpisode, sha, write_json
from viobench.tools.datasets import storage
from viobench.tools.geometry import interpolate_poses, poses_to_matrices


@lru_cache(maxsize=None)
def asset_key(raw):
    raw = raw.removeprefix('conta:')
    for path in [Path(raw), ROOT.parent / 'gen/conta' / Path(raw).name]:
        if path.is_file():
            return 'sha256:' + sha(path)
    if len(raw) == 40 and all(c in '0123456789abcdef' for c in raw.lower()):
        return 'conta:' + raw.lower()
    return None


def describe(flight, training, model_selection):
    episode_id = flight['episode']
    archive = WORK / 'baseline/pool' / (episode_id + '.zip')
    episode = SensorEpisode(archive, 1200)
    meta = json.loads(episode.tree.read_bytes("episode.json")).get("meta", {})
    raw = meta.get('flight', {}).get('glb') or meta.get('spawn', {}).get('scene') or ''
    key = asset_key(raw)
    gt_times, gt = storage._read_csv(episode.tree.read_bytes('mav0/state_groundtruth_estimate0/data.csv'))
    body = np.column_stack((gt[:, 1:4], gt[:, 5:8], gt[:, 4]))
    body0 = interpolate_poses((gt_times-episode.origin)/1e9, body, episode.times[:1])
    camera0 = poses_to_matrices(body0)[0] @ episode.Tbc
    world_up_camera0 = camera0[2, :3]
    data = HERE / 'runs' / episode_id / 'trajectories.npz'
    out = {'episode': episode_id, 'asset_key': key,
           'training_asset': None if key is None else key in training,
           'model_selection_asset': None if key is None else key in model_selection,
           'arms': {}}
    cache_name = episode_id + '.npz'
    cache_path = HERE / 'cache' / cache_name
    if not cache_path.exists():
        cache_path = WORK / 'provider/screen' / cache_name
    with np.load(cache_path, allow_pickle=False) as maps:
        exact = maps['exact'][::10, ::4, ::4]
        cnn = maps['cnn'][::10, ::4, ::4]
        valid = (exact > .1) & (exact < 100) & (cnn > .1) & (cnn < 100)
        log_error = np.full_like(exact, np.nan)
        log_error[valid] = np.log(cnn[valid]) - np.log(exact[valid])
        scale = np.nanmedian(log_error, axis=(1, 2))
        local = log_error - scale[:, None, None]
        out['depth_grid'] = {
            'sampling': 'one in ten frames, every fourth pixel on 128x96 map',
            'flight_scale_log_median': float(np.nanmedian(scale)),
            'frame_scale_log_rms': float(np.sqrt(np.nanmean(scale*scale))),
            'local_log_error_rms': float(np.sqrt(np.nanmean(local*local))),
            'log_error_rms': float(np.sqrt(np.nanmean(log_error*log_error))),
        }
    with np.load(data, allow_pickle=False) as seq:
        for name in ARMS:
            error = seq[name][:, :3] - seq['truth']
            vert = error @ world_up_camera0
            raw_sq = np.einsum('ij,ij->i', error, error)
            horiz_sq = np.maximum(0, raw_sq - vert*vert)
            out['arms'][name] = {
                'horizontal_rmse_m': float(np.sqrt(horiz_sq.mean())),
                'vertical_rmse_m': float(np.sqrt(np.mean(vert*vert))),
                'position_error_at_time_m': {str(t): float(np.sqrt(raw_sq[np.searchsorted(episode.times, t)]))
                                             for t in [.5, 1, 2, 5, 10, 30]},
            }
    return out


def main():
    membership = json.loads((ROOT / 'research/stage2_depth_full/membership_full.json').read_text())
    summary = json.loads((HERE/'summary.json').read_text())
    training = {row['asset_key'] for row in membership['train']}
    selection = {row['asset_key'] for row in membership['val']}
    rows = [describe(flight, training, selection) for flight in summary['flights']]
    write_json(HERE / 'diagnostics.json', {
        'axis': 'world Z expressed in camera 0 axes, using timestamp-aligned ground truth after playback',
        'membership': 'epoch-95 full corpus manifest, by canonical mesh content or opaque asset ID',
        'flights': rows,
    })
    print(len(rows), 'flights;', sum(row['training_asset'] is True for row in rows),
          'assets seen in training;', sum(row['training_asset'] is None for row in rows), 'unresolved')


if __name__ == '__main__':
    main()
