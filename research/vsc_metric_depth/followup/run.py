#!/usr/bin/env python3
"""Run the matched 24-flight depth comparison on resident validation data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = HERE.parent
UPDATE = WORK / 'update'
PROVIDER = WORK / 'provider'
sys.path[:0] = [
    str(ROOT / 'research/depth_translation_playback'), str(PROVIDER),
    '/dev/shm/sebastian-vio/viobench',
]
from playback import SensorEpisode, sha
from cache import DepthCache
from transport import playback
from viobench.tools.runner.engine import Engine
from viobench.tools.runner.sandbox import Sandbox

TOOL = ROOT.parent / 'tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'
NATIVE = Path('/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native')
ARMS = {
    'off': ('row10', 'off'),
    'exact_seed': ('seed', 'exact'),
    'exact_row10': ('row10', 'exact'),
    'cnn_seed': ('seed', 'cnn'),
    'cnn_row10': ('row10', 'cnn'),
    'cnn_row30': ('row30', 'cnn'),
}


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def build_variants():
    subprocess.run([sys.executable, UPDATE / 'generate.py'], check=True)
    outputs = {}
    for name, mode, sigma in [('seed', 1, .10), ('row10', 3, .10), ('row30', 3, .30)]:
        work = HERE / 'build' / name
        work.mkdir(parents=True, exist_ok=True)
        source = (UPDATE / 'solution.c').read_text()
        if mode == 3:
            declaration = 'static int64_t md_stamp = -1;'
            source = source.replace(declaration, declaration + '''
static double md_stats[4];
__attribute__((export_name("depth_stats"))) double *depth_stats(void) { return md_stats; }
''', 1)
            old = 'rr[row]=w*(log(md_z)-log(pc[2]));'
            assert source.count(old) == 1
            source = source.replace(old, '''
        const double depth_residual = log(md_z)-log(pc[2]);
        rr[row]=w*depth_residual;
        if (!g_dx) {
            md_stats[0] += 1;
            md_stats[1] += depth_residual;
            md_stats[2] += depth_residual*depth_residual;
            md_stats[3] += fabs(depth_residual) > 3*METRIC_DEPTH_SIGMA;
        }''')
        (work / 'solution.c').write_text(source)
        shutil.copyfile(UPDATE / 'CMakeLists.txt', work / 'CMakeLists.txt')
        flags = f'-DMETRIC_DEPTH_MODE={mode} -DMETRIC_DEPTH_SIGMA={sigma}'
        subprocess.run(['cmake', '-S', work, '-B', work / 'out', f'-DCMAKE_TOOLCHAIN_FILE={TOOL}',
                        f'-DVIOBENCH_NATIVE_DIR={NATIVE}', f'-DCMAKE_C_FLAGS={flags}'], check=True)
        subprocess.run(['cmake', '--build', work / 'out', '-j1'], check=True)
        outputs[name] = work / 'out/solution.wasm'
    return outputs


def cache_flight(archive, device):
    resident = PROVIDER / 'screen' / (archive.stem + '.npz')
    if resident.exists() and resident.with_suffix('.json').exists():
        return resident
    path = HERE / 'cache' / resident.name
    if not path.exists() or not path.with_suffix('.json').exists():
        subprocess.run([sys.executable, '-u', PROVIDER / 'build_cache.py',
                        archive.resolve(), path, '--device', device], check=True)
    return path


def evaluate(archive, cache_file, variants, wasm_hashes, *, arms=ARMS, cache_adapter=None,
             output_dir=HERE / 'runs', before_step=None):
    target = output_dir / archive.stem
    target.mkdir(parents=True, exist_ok=True)
    result = target / 'result.json'
    cache_hash = sha(cache_file)
    if result.exists():
        old = json.loads(result.read_text())
        if (old['wasm_sha256'] == wasm_hashes and old['cache_sha256'] == cache_hash
                and set(old['scores']) == set(arms)):
            return old
    cache = DepthCache(cache_file)
    episode = SensorEpisode(archive, 1200)
    if (len(episode.stamps) != 1200 or len(cache.ts) > len(episode.stamps)
            or not np.array_equal(cache.ts, episode.stamps[:len(cache.ts)])):
        raise ValueError(f'{archive.stem}: invalid cached exposure timestamps')
    engine = Engine()
    guests = {name: Sandbox(variants[variant], engine, log_dir=target / name)
              for name, (variant, _) in arms.items()}
    states = {name: np.empty((1200, 13)) for name in arms}
    fuel = {name: np.empty(1200, np.int64) for name in arms}

    def collect(index, _time, step, _guests):
        for name, value in step.items():
            states[name][index, :7] = value.pose
            states[name][index, 7:] = value.twist
            fuel[name][index] = value.fuel

    playback(episode, guests, cache_adapter(cache) if cache_adapter else cache,
             {name: source for name, (_, source) in arms.items()}, collect, before_step)
    truth = episode.truth()
    scores = {}
    for name, (variant, source) in arms.items():
        if not np.isfinite(states[name]).all():
            raise ValueError(f'{archive.stem}: nonfinite trajectory for {name}')
        error = states[name][:, :3] - truth
        squared_error = error * error
        score = {
            'ate_m': float(np.sqrt(squared_error.sum(axis=1).mean())),
            'mean_fuel': float(fuel[name].mean()),
            'p95_fuel': float(np.quantile(fuel[name], .95)),
            'peak_fuel': int(fuel[name].max()),
        }
        if variant.startswith('row') and source != 'off':
            g = guests[name]
            ptr = g.instance.exports(g.store)['depth_stats'](g.store)
            count, total, squares, beyond = np.frombuffer(g.memory.read(g.store, ptr, ptr+32), dtype='<f8')
            score['depth_residual'] = {
                'attempted_rows': int(count),
                'mean_log_error': float(total/count) if count else None,
                'rms_log_error': float(np.sqrt(squares/count)) if count else None,
                'fraction_beyond_3sigma': float(beyond/count) if count else None,
            }
        scores[name] = score
    np.savez_compressed(target / 'trajectories.npz', timestamps_ns=episode.stamps, truth=truth,
                        **states, **{'fuel_' + name: value for name, value in fuel.items()})
    data = {'episode': archive.stem, 'cache_sha256': cache_hash,
            'wasm_sha256': wasm_hashes, 'scores': scores}
    write_json(result, data)
    return data


def summarize(flights, expected, *, arms=ARMS, output=HERE / 'summary.json'):
    rng = np.random.default_rng(116)
    off = np.array([r['scores']['off']['ate_m'] for r in flights])
    summary = {}
    for name in arms:
        scores = [r['scores'][name] for r in flights]
        ate = np.array([s['ate_m'] for s in scores])
        delta = ate-off
        draws = delta[rng.integers(0, len(delta), size=(5000, len(delta)))].mean(axis=1)
        summary[name] = dict(
            mean_ate_m=float(ate.mean()), median_ate_m=float(np.median(ate)),
            worst_ate_m=float(ate.max()), hard_top6_baseline_mean_ate_m=float(ate[np.argsort(off)[-6:]].mean()),
            mean_delta_m=float(delta.mean()), paired_95_ci_m=np.quantile(draws, [.025, .975]).tolist(),
            improved=int((delta < -1e-9).sum()), degraded=int((delta > 1e-9).sum()),
            mean_fuel=float(np.mean([s['mean_fuel'] for s in scores])),
            peak_fuel=max(s['peak_fuel'] for s in scores), by_scene={},
        )
        for code, scene in [('fo', 'forest'), ('ro', 'room'), ('wa', 'warehouse')]:
            mask = np.array([f'-{code}-' in r['episode'] for r in flights])
            if mask.any():
                summary[name]['by_scene'][scene] = dict(
                    n=int(mask.sum()), mean_ate_m=float(ate[mask].mean()),
                    mean_delta_m=float(delta[mask].mean()),
                )
    write_json(output, dict(completed=len(flights), expected=expected,
                            summary=summary, flights=flights,
                            fuel_scope='WASM filter with residual counters, host inference excluded'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    pool = WORK / 'baseline/pool'
    first = ['s3v3va-fo-9300452', 's3v3va-ro-9300005', 's3v3va-wa-9300300']
    paths = sorted(pool.glob('*.zip'), key=lambda p: (first.index(p.stem) if p.stem in first else len(first), p.stem))
    if len(paths) != 24 or len({path.resolve() for path in paths}) != 24:
        raise ValueError('expected exactly 24 distinct local VAL archives')
    write_json(HERE / 'manifest.json', dict(episodes=[p.stem for p in paths], arms=ARMS))
    subprocess.run([sys.executable, ROOT / 'research/stage1_20261128/storage/capacity_gate.py', 'check'], check=True)
    variants = build_variants()
    hashes = {name: sha(path) for name, path in variants.items()}
    complete = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        cache = worker.submit(cache_flight, paths[0], args.device)
        for i, path in enumerate(paths):
            current = cache.result()
            if i + 1 < len(paths):
                cache = worker.submit(cache_flight, paths[i+1], args.device)
            result = evaluate(path, current, variants, hashes)
            complete.append(result)
            summarize(complete, len(paths))
            print(f"{len(complete)}/24 {path.stem}: " +
                  ' '.join(f'{k}={v["ate_m"]:.3f}' for k, v in result['scores'].items()), flush=True)


if __name__ == '__main__':
    main()
