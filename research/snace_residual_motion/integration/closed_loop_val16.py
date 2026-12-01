#!/usr/bin/env python3
"""Closed-loop host-injected pre-A2 factor replay on the 16 validation flights.

Tests a trained residual checkpoint against both the unmodified baseline (off)
and the zero-residual control (feeding prior_body_m[:,0] alone as a factor)
to isolate model signal from filter perturbation.
"""
import argparse
import concurrent.futures
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
SEBASTIAN = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BASE / 'learning'))
sys.path.insert(0, str(HERE))

from core import contiguous
from eval_val16 import load_model
from research.single_model.run_variant import run_guest_fast


def predict_rows(fid, shard_path, track_path, ck, model):
    stats = ck['stats']
    mean = np.asarray(stats['mean'], dtype=np.float64)
    std = np.asarray(stats['std'], dtype=np.float64)
    with np.load(shard_path, allow_pickle=False) as z:
        a_ns = z['anchor_ns']
        e_ns = z['endpoint_ns']
        x = z['global_features']
        gm = (z['global_mask'].astype(bool) if 'global_mask' in z else np.isfinite(x)) & np.isfinite(x)
        gf = np.where(gm, (x - mean) / std, 0.0).astype(np.float32)
        priors = z['prior_body_m'].astype(np.float32)
        pm = z['prior_mask']
        images = z['images'] if 'images' in z else None

    reset_mask = np.zeros(len(a_ns), dtype=bool)
    reset_mask[0] = True
    if len(a_ns) > 1:
        reset_mask[1:] = ~contiguous(a_ns, e_ns)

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
            np.testing.assert_array_equal(e_ns, tz['endpoint_ns'])
            batch['tracks'] = torch.from_numpy(tz['tracks']).unsqueeze(0)
            batch['track_mask'] = torch.from_numpy(tz['track_mask']).unsqueeze(0)

    params = inspect.signature(model.forward).parameters
    with torch.no_grad():
        out = model(**{k: v for k, v in batch.items() if k in params})
        res = (out[0] if isinstance(out, tuple) else out).squeeze(0).numpy()

    prod_b = priors[:, 0, :]
    return [(float(a_ns[i] * 1e-9), float(e_ns[i] * 1e-9), prod_b[i], prod_b[i] + res[i]) for i in range(len(a_ns))]


def run_one(fid, rows, work_dir, var, gate=11.345, run_zero_ctrl=False):
    w = work_dir / fid
    w.mkdir(parents=True, exist_ok=True)
    result = w / 'result.json'
    if result.exists():
        return json.loads(result.read_text())

    src = w / 'src'
    subprocess.run([sys.executable, str(ROOT / 'research/translation_epoch74_vsc/fusion/build.py'), str(src), '--base', 'snace_vsc'],
                   stdout=subprocess.DEVNULL, check=True, timeout=900)
    p = src / 'solution.c'
    s = p.read_text().replace('#include "bridge.h"', '#include "bridge.h"\n#include "pairs.h"')
    s = s.replace('    dt_frame_time = t;', '    dt_frame_time = t;\n    if (!initialized) sf=0; else sf++;')
    hook = f'''    if(sf>0 && sf<1200 && sf%5==0) {{ const Pair *z=&pairs[sf/5-1]; int match=0;
      for(int c=0;c<nclones;c++) if(fabs(clones[c].dt_time-z->ta)<1e-9) match++;
      if(fabs(t-z->tb)>1e-8) fprintf(stderr,"BAD_TIME %d\\n",sf);
      int status=match==1?6:4;
#if ARM == 1
      if(dt_queue(z->ta,t,z->v[0],z->v[1],z->v[2],{var:.10g},{gate:.10g})) {{dt_apply(t);status=dt_status();}} else status=7;
#elif ARM == 2
      if(dt_queue(z->ta,t,z->p0[0],z->p0[1],z->p0[2],{var:.10g},{gate:.10g})) {{dt_apply(t);status=dt_status();}} else status=7;
#endif
      fprintf(stderr,"EVENT %d %d\\n",sf,status);
    }}
'''
    old = '    dt_apply(t);\n    vision(frame);'
    assert s.count(old) == 1
    s = s.replace(old, '    vision(frame);\n' + hook)
    p.write_text(s)

    assert len(rows) == 239
    head = ['typedef struct {double ta,tb,p0[3],v[3];} Pair;', 'static const Pair pairs[239]={']
    for ta, tb, p0, v in rows:
        head.append('{%.17g,%.17g,{%s},{%s}},' % (ta, tb, ','.join('%.17g' % x for x in p0), ','.join('%.17g' % x for x in v)))
    (src / 'pairs.h').write_text('\n'.join(head + ['};', 'static int sf;']) + '\n')

    pool = w / 'pool'
    pool.mkdir(exist_ok=True)
    link = pool / f'{fid}.zip'
    if not link.exists():
        link.symlink_to(BASE / 'dataset/pool' / f'{fid}.zip')

    arms_to_run = [('off', 0), ('model', 1)] + ([('zero_ctrl', 2)] if run_zero_ctrl else [])
    arms = {}
    for name, arm in arms_to_run:
        b = w / f'build_{name}'
        cfg = ['cmake', '-S', str(src), '-B', str(b),
               f'-DCMAKE_TOOLCHAIN_FILE={SEBASTIAN}/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake',
               '-DVIOBENCH_NATIVE_DIR=/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native',
               f'-DCMAKE_C_FLAGS=-DARM={arm}']
        for cmd in (cfg, ['cmake', '--build', str(b), '--parallel', '1']):
            subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True, timeout=900)
        score = run_guest_fast(b / 'solution.wasm', pool, w / 'scores', workers=1, name=name)
        row = json.loads(score.read_text())['rows'][0]
        assert row.get('completed') and not row.get('failure') and not row.get('filled_full', 0), row
        log = next((score.parent / fid / 'report/logs').glob('*/stderr.txt')).read_text()
        assert 'BAD_TIME' not in log
        ev = [tuple(map(int, x)) for x in re.findall(r'^EVENT (\d+) (\d+)$', log, re.M)]
        arms[name] = {
            'ate_full_m': row['ate_full'],
            'max_fuel': row.get('max_fuel'),
            'events': len(ev),
            'status_counts': {str(k): sum(x[1] == k for x in ev) for k in (2, 3, 4, 5, 6, 7)},
        }
    out = {'flight': fid, 'var': var, 'arms': arms}
    result.write_text(json.dumps(out, indent=2) + '\n')
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--name', required=True)
    p.add_argument('--var', type=float, default=0.04)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--zero-ctrl', action='store_true')
    args = p.parse_args()

    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TMPDIR='/tmp')
    ck, model = load_model(args.checkpoint)
    manifest = json.loads((BASE / 'dataset/manifest.json').read_text())
    work_dir = HERE / 'closed_loop_runs' / args.name
    work_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for r in manifest['val']:
        fid = r['id']
        rows = predict_rows(fid, BASE / 'dataset/shards_v2/val' / f'{fid}.npz',
                            BASE / 'dataset/track_shards_v2/val' / f'{fid}.npz', ck, model)
        tasks.append((fid, rows))

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, fid, rows, work_dir, args.var, run_zero_ctrl=args.zero_ctrl): fid for fid, rows in tasks}
        for f in concurrent.futures.as_completed(futs):
            res = f.result()
            results.append(res)
            off = res['arms']['off']['ate_full_m']
            mod = res['arms']['model']['ate_full_m']
            zc = f" zero_ctrl={res['arms']['zero_ctrl']['ate_full_m']:.4f}" if 'zero_ctrl' in res['arms'] else ''
            print(f"{res['flight']}: off={off:.4f} model={mod:.4f}{zc}", flush=True)

    off_m = [r['arms']['off']['ate_full_m'] for r in results]
    mod_m = [r['arms']['model']['ate_full_m'] for r in results]
    summary = {
        'checkpoint': str(args.checkpoint),
        'var': args.var,
        'scope': 'closed-loop host-injected pre-A2 factor replay on val16; excludes model inference fuel',
        'off_mean_ate_m': float(np.mean(off_m)),
        'model_mean_ate_m': float(np.mean(mod_m)),
        'off_median_ate_m': float(np.median(off_m)),
        'model_median_ate_m': float(np.median(mod_m)),
        'improved_vs_off': sum(1 for a, b in zip(mod_m, off_m) if a < b),
        'flights': len(results),
        'rows': sorted(results, key=lambda x: x['flight']),
    }
    if args.zero_ctrl:
        zc_m = [r['arms']['zero_ctrl']['ate_full_m'] for r in results]
        summary['zero_ctrl_mean_ate_m'] = float(np.mean(zc_m))
        summary['zero_ctrl_median_ate_m'] = float(np.median(zc_m))
        summary['improved_vs_zero_ctrl'] = sum(1 for a, b in zip(mod_m, zc_m) if a < b)
    (work_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('SUMMARY:', json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
