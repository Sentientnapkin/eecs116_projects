#!/usr/bin/env python3
"""Exploratory depth timing screen on four cached VAL flights."""
import argparse
import json
import time

from run import HERE, WORK, PROVIDER, evaluate, sha, summarize, write_json

EPISODES = [
    's3v3va-fo-9300452', 's3v3va-ro-9300005', 's3v3va-wa-9300300',
    's3v3va-fo-9300463',
]
ARMS = {
    'off': ('row10', 'off'),
    'cnn_seed_first2s': ('seed', 'startup'),
    'cnn_seed_after2s': ('seed', 'later'),
    'cnn_row30_first2s': ('row30', 'startup'),
    'cnn_row30_after2s': ('row30', 'later'),
}


class TimedDepth:
    """Select measurement exposures. Previously captured clone maps stay valid."""
    def __init__(self, cache):
        self.cache = cache
        self.end = int(cache.ts[0]) + 2_000_000_000

    def get(self, timestamp, mode):
        if (mode == 'startup' and timestamp < self.end) or (mode == 'later' and timestamp >= self.end):
            return self.cache.get(timestamp, 'cnn')
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-startup-row', action='store_true',
                        help='check the startup-only row on the full proxy')
    args = parser.parse_args()
    variants = {name: HERE / 'build' / name / 'out/solution.wasm'
                for name in ('row10', 'row30', 'seed')}
    hashes = {name: sha(path) for name, path in variants.items()}
    arms = ARMS
    episodes = EPISODES
    output = HERE / 'timing'
    result_file = HERE / 'timing_summary.json'
    selection = 'three original screen flights plus large forest regression'
    if args.full_startup_row:
        arms = {'off': ARMS['off'], 'cnn_row30_first2s': ARMS['cnn_row30_first2s']}
        episodes = json.loads((HERE / 'manifest.json').read_text())['episodes']
        output = HERE / 'timing24'
        result_file = HERE / 'timing24_summary.json'
        selection = 'full 24-flight public VAL proxy; arm selected after four-flight timing screen'
    results = []
    for eid in episodes:
        cache = PROVIDER / 'screen' / (eid + '.npz')
        if not cache.exists():
            cache = HERE / 'cache' / cache.name
        for attempt in range(60):
            if cache.exists() and cache.with_suffix('.json').exists():
                break
            time.sleep(10)
        else:
            raise TimeoutError(f'cache unavailable: {cache}')
        path = WORK / 'baseline/pool' / (eid + '.zip')
        prior = HERE / 'timing' / eid / 'result.json'
        if args.full_startup_row and prior.exists():
            result = json.loads(prior.read_text())
            if result['wasm_sha256'] != hashes or result['cache_sha256'] != sha(cache):
                raise ValueError(f'startup screen artifact hash changed: {eid}')
            result['scores'] = {name: result['scores'][name] for name in arms}
        else:
            result = evaluate(path, cache, variants, hashes, arms=arms, cache_adapter=TimedDepth,
                              output_dir=output)
        results.append(result)
        print(eid, {k: round(v['ate_m'], 4) for k, v in result['scores'].items()}, flush=True)
        write_json(result_file, {'cutoff_s': 2, 'exposure_intervals': arms,
                                 'selection': selection, 'completed': len(results),
                                 'expected': len(episodes), 'flights': results})
    summarize(results, len(episodes), arms=arms, output=output / 'rollup.json')


if __name__ == '__main__':
    main()
