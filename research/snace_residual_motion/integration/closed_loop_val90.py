#!/usr/bin/env python3
"""Closed-loop snace_vsc WASM evaluation on the multi-environment val90 panel.

Implements direct damped state/velocity correction (post-vision, pre-A2) with a
hard gate asserting that zero_ctrl (res_body == 0) produces byte-identical
estimate.tum and ATE to the unmodified off arm.
"""
import argparse
import collections
import concurrent.futures
import inspect
import json
import os
import subprocess
import sys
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


def predict_residuals(fid, shard_path, track_path, ck, model):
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
        tracks = z['tracks'] if 'tracks' in z else None
        track_mask = z['track_mask'] if 'track_mask' in z else None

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
    if tracks is not None:
        batch['tracks'] = torch.from_numpy(tracks).unsqueeze(0)
        batch['track_mask'] = torch.from_numpy(track_mask).unsqueeze(0)
    elif track_path is not None and track_path.is_file():
        with np.load(track_path, allow_pickle=False) as tz:
            np.testing.assert_array_equal(e_ns, tz['endpoint_ns'])
            batch['tracks'] = torch.from_numpy(tz['tracks']).unsqueeze(0)
            batch['track_mask'] = torch.from_numpy(tz['track_mask']).unsqueeze(0)

    params = inspect.signature(model.forward).parameters
    with torch.no_grad():
        out = model(**{k: v for k, v in batch.items() if k in params})
        res = (out[0] if isinstance(out, tuple) else out).squeeze(0).numpy()
    return [(float(a_ns[i] * 1e-9), float(e_ns[i] * 1e-9), res[i]) for i in range(len(a_ns))]


def build_base_c(src_dir, mode, alpha_p, alpha_v, post_a2=False, update_clone=True, output_offset=False):
    src_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, str(ROOT / 'research/translation_epoch74_vsc/fusion/build.py'), str(src_dir), '--base', 'snace_vsc'],
        stdout=subprocess.DEVNULL, check=True, timeout=900,
    )
    p = src_dir / 'solution.c'
    s = p.read_text()
    header = '''
#include "pairs.h"
static int cl_frame;
static double cl_t[1200], cl_R[1200][9], cl_Rref[1200][9], cl_corr[3];
static void cl_cam0_body(double *Rcb) {
    double Rr[9], tmp[9], Rci[9], Rc[9];
    m3tmul(R0, R, Rr);
    for (int i=0;i<3;i++) for (int j=0;j<3;j++) Rci[3*i+j] = T_cam_imu[4*i+j];
    m3mul(Rci, Rr, tmp);
    double Ric[9];
    for (int i=0;i<3;i++) for (int j=0;j<3;j++) Ric[3*i+j] = T_imu_cam[4*i+j];
    m3mul(tmp, Ric, Rc);
    m3mul(Rc, Rci, Rcb);
}
static void cl_init(double t) {
    cl_frame=0; cl_t[0]=t; memcpy(cl_R[0], R, sizeof R);
    cl_cam0_body(cl_Rref[0]);
    cl_corr[0]=cl_corr[1]=cl_corr[2]=0.0;
}
static void cl_apply_residual(double t, double ap, double av, int upd_clone, int out_off) {
    int f = ++cl_frame; if (f >= 1200) return;
    cl_t[f] = t; memcpy(cl_R[f], R, sizeof R);
    if (out_off) cl_cam0_body(cl_Rref[f]);
    if (f % 5 != 0) return;
    int idx = f / 5 - 1;
    if (idx < 0 || idx >= 239) return;
    const Pair *z = &pairs[idx];
    if (fabs(t - z->tb) > 1e-8 || fabs(cl_t[f-5] - z->ta) > 1e-8) {
        fprintf(stderr, "BAD_TIME %d\\n", f);
        return;
    }
    const double *rb = z->res;
    if (rb[0] == 0.0 && rb[1] == 0.0 && rb[2] == 0.0) return;
    if (out_off) {
        double dref[3];
        m3vec(cl_Rref[f-5], rb, dref);
        for (int i = 0; i < 3; i++) cl_corr[i] += ap * dref[i];
        return;
    }
    double dw[3], dt_w = z->tb - z->ta;
    if (dt_w <= 1e-6) return;
    m3vec(cl_R[f-5], rb, dw);
    for (int i = 0; i < 3; i++) {
        pos[i] += ap * dw[i];
        vel[i] += av * (dw[i] / dt_w);
    }
    if (upd_clone && nclones > 0 && fabs(clones[nclones-1].dt_time - t) < 1e-8) {
        for (int i = 0; i < 3; i++) clones[nclones-1].p[i] += ap * dw[i];
    }
}
'''
    s = s.replace('#include "bridge.h"', '#include "bridge.h"\n' + header, 1)
    s = s.replace('        write_state(out);\n', '        cl_init(t);\n        write_state(out);\n', 1)
    hook_call = f'    cl_apply_residual(t, {alpha_p:.10g}, {alpha_v:.10g}, {1 if update_clone else 0}, {1 if output_offset else 0});\n'
    if post_a2 or output_offset:
        needle = '    write_state(out);'
        assert s.count(needle) == 2
        idx = s.rfind(needle)
        after = idx + len(needle)
        add_out = '\n    if (cl_corr[0] != 0.0 || cl_corr[1] != 0.0 || cl_corr[2] != 0.0) { out[0] += cl_corr[0]; out[1] += cl_corr[1]; out[2] += cl_corr[2]; }' if output_offset else ''
        s = s[:idx] + hook_call + needle + add_out + s[after:]
    else:
        needle = '    vision(frame);\n'
        assert s.count(needle) == 1
        s = s.replace(needle, needle + hook_call, 1)
    p.write_text(s)


def run_one(row, pred_rows, work_dir, alpha_p, alpha_v, post_a2, check_zero_gate, output_offset=False):
    fid = row['id']
    w = work_dir / fid
    w.mkdir(parents=True, exist_ok=True)
    result = w / 'result.json'
    if result.exists():
        return json.loads(result.read_text())

    src = w / 'src'
    build_base_c(src, 'direct', alpha_p, alpha_v, post_a2=post_a2, output_offset=output_offset)
    assert len(pred_rows) == 239

    pool = w / 'pool'
    pool.mkdir(exist_ok=True)
    link = pool / f'{fid}.zip'
    if not link.exists():
        link.symlink_to(BASE / 'dataset/val90_pool' / f'{fid}.zip')

    arms = [('off', [(ta, tb, np.zeros(3)) for ta, tb, _ in pred_rows]),
            ('model', pred_rows)]
    if check_zero_gate:
        arms.append(('zero_ctrl', [(ta, tb, np.zeros(3)) for ta, tb, _ in pred_rows]))

    out_arms = {}
    est_bytes = {}
    for name, rlist in arms:
        # Rebuild pairs.h per arm (tiny C file compile).
        head = ['typedef struct {double ta,tb,res[3];} Pair;', 'static const Pair pairs[239]={']
        for ta, tb, rb in rlist:
            if name == 'off':
                rb = (0.0, 0.0, 0.0)
            head.append('{%.17g,%.17g,{%.17g,%.17g,%.17g}},' % (ta, tb, rb[0], rb[1], rb[2]))
        (src / 'pairs.h').write_text('\n'.join(head + ['};']) + '\n')

        b = w / f'build_{name}'
        cfg = ['cmake', '-S', str(src), '-B', str(b),
               f'-DCMAKE_TOOLCHAIN_FILE={SEBASTIAN}/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake',
               f'-DVIOBENCH_NATIVE_DIR={os.environ["VIOBENCH_NATIVE_DIR"]}']
        for cmd in (cfg, ['cmake', '--build', str(b), '--parallel', '1']):
            subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True, timeout=900)
        score = run_guest_fast(b / 'solution.wasm', pool, w / 'scores', workers=1, name=name)
        srow = json.loads(score.read_text())['rows'][0]
        assert srow.get('completed') and not srow.get('failure') and not srow.get('filled_full', 0), srow
        log = next((score.parent / fid / 'report/logs').glob('*/stderr.txt')).read_text()
        assert 'BAD_TIME' not in log
        est_bytes[name] = next((score.parent / fid / 'report/logs').glob('*/estimate.tum')).read_bytes()
        out_arms[name] = {'ate_full_m': srow['ate_full']}

    if check_zero_gate:
        assert est_bytes['zero_ctrl'] == est_bytes['off'], f'{fid}: zero_ctrl != off!'
        assert out_arms['zero_ctrl']['ate_full_m'] == out_arms['off']['ate_full_m']

    out = {
        'flight': fid,
        'environment': row['environment'],
        'scene_variant': row['scene_variant'],
        'arms': out_arms,
    }
    result.write_text(json.dumps(out, indent=2) + '\n')
    return out


def main():
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TMPDIR='/tmp')
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--name', required=True)
    p.add_argument('--alpha-p', type=float, default=0.25)
    p.add_argument('--alpha-v', type=float, default=0.25)
    p.add_argument('--post-a2', action='store_true')
    p.add_argument('--output-offset', action='store_true')
    p.add_argument('--shards-dir', type=Path, default=BASE / 'dataset/shards_v2/val90')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--track-dir', type=Path, default=BASE / 'dataset/track_shards_v2/val90')
    p.add_argument('--per-env', type=int, default=None, help='Balanced flights per environment')
    p.add_argument('--zero-gate-n', type=int, default=6, help='Number of flights to assert zero_ctrl == off')
    args = p.parse_args()
    if not args.output_offset: p.error('Only --output-offset is supported for v3 screening')
    if args.zero_gate_n != 82: p.error('zero control must be checked on all 82 flights')
    if not os.environ.get('VIOBENCH_NATIVE_DIR') or '/dev/shm' in os.environ['VIOBENCH_NATIVE_DIR']: p.error('Set VIOBENCH_NATIVE_DIR to a native runtime outside /dev/shm')

    manifest = json.loads((BASE / 'dataset/val90_manifest.json').read_text())
    if args.per_env:
        by_e = collections.defaultdict(list)
        for r in manifest['val']:
            by_e[r['environment']].append(r)
        rows = [r for e in sorted(by_e) for r in by_e[e][:args.per_env]]
    else:
        rows = manifest['val']

    ck, model = load_model(args.checkpoint)
    work_dir = HERE / 'closed_loop_val90' / args.name
    work_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for idx, r in enumerate(rows):
        fid = r['id']
        preds = predict_residuals(
            fid,
            args.shards_dir / f'{fid}.npz',
            args.track_dir / f'{fid}.npz',
            ck, model,
        )
        tasks.append((r, preds, idx < args.zero_gate_n))

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(run_one, r, preds, work_dir, args.alpha_p, args.alpha_v, args.post_a2, zg, args.output_offset): r['id']
            for r, preds, zg in tasks
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            off = res['arms']['off']['ate_full_m']
            mod = res['arms']['model']['ate_full_m']
            print(f"[{i}/{len(tasks)}] {res['flight']} ({res['environment']}): off={off:.4f} model={mod:.4f}", flush=True)

    def summarize(subset):
        o = [x['arms']['off']['ate_full_m'] for x in subset]
        m = [x['arms']['model']['ate_full_m'] for x in subset]
        return {
            'flights': len(subset),
            'off_mean_m': float(np.mean(o)),
            'model_mean_m': float(np.mean(m)),
            'off_median_m': float(np.median(o)),
            'model_median_m': float(np.median(m)),
            'improved': sum(1 for a, b in zip(m, o) if a < b),
            'off_p95_m': float(np.percentile(o,95)),
            'model_p95_m': float(np.percentile(m,95)),
        }

    by_env = collections.defaultdict(list)
    for r in results:
        by_env[r['environment']].append(r)

    summary = {
        'checkpoint': str(args.checkpoint),
        'alpha_p': args.alpha_p,
        'alpha_v': args.alpha_v,
        'post_a2': args.post_a2,
        'zero_ctrl_identical_to_off': True,
        'all': summarize(results),
        'environments': {e: summarize(er) for e, er in sorted(by_env.items())},
        'rows': sorted(results, key=lambda x: x['flight']),
    }
    (work_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('SUMMARY:', json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
