#!/usr/bin/env python3
"""Step 2.1 — Byte-exact parity check: v3_src/out/solution.wasm vs runs/val90_prod/<flight>/estimate.tum

Runs v3_src WASM on one cached val90 Warehouse flight (high visual activity) and diffs
the produced estimate.tum against the production reference in val90_prod.

Pass gate: byte-for-byte identical (diff exit code 0, max_abs_err == 0.0).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRM = HERE.parent
ROOT = SRM.parents[1]

os.environ.setdefault('TMPDIR', '/tmp')
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TMPDIR='/tmp', HF_HOME='/data/backups/rganapa/Sebastian/tmp/hf', HF_DATASETS_CACHE='/data/backups/rganapa/Sebastian/tmp/hf')

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SRM / 'integration'))

from research.single_model.run_variant import run_guest_fast

V3_WASM = HERE / 'v3_src/out/solution.wasm'
VAL90_POOL = HERE / 'val90_pool'
VAL90_PROD = HERE / 'runs/val90_prod'

# Pick a Warehouse flight (heavy visual activity) that has a production reference
def pick_flight():
    for fid in sorted(VAL90_PROD.iterdir()):
        if '-wa-h' in fid.name:
            tum = next(fid.glob('*/*/report/logs/*/estimate.tum'), None)
            if tum and (VAL90_POOL / (fid.name + '.zip')).exists():
                return fid.name, tum
    raise FileNotFoundError('No suitable val90 warehouse flight found')


def main():
    if not V3_WASM.exists():
        print(f'ERROR: v3 WASM not found: {V3_WASM}', flush=True)
        sys.exit(1)

    fid, prod_tum = pick_flight()
    print(f'Parity flight: {fid}', flush=True)
    print(f'Production TUM: {prod_tum}', flush=True)

    # Stage only this one flight's zip for run_guest_fast
    with tempfile.TemporaryDirectory(dir='/tmp', prefix='v3_parity_') as td:
        td = Path(td)
        zip_src = VAL90_POOL / (fid + '.zip')
        (td / 'episodes').mkdir()
        (td / 'episodes' / (fid + '.zip')).symlink_to(zip_src)

        out_dir = td / 'runs'
        scores_json = run_guest_fast(
            V3_WASM,
            td / 'episodes',
            out_dir,
            workers=1,
            name='v3_parity',
        )
        rows = json.loads(scores_json.read_text())['rows']
        r0 = rows[0]
        if r0.get('failure') or not r0.get('completed', True):
            print(f'FAIL: v3 WASM run failed: {r0}', flush=True)
            sys.exit(2)

        # Find new estimate.tum
        v3_tum = next(
            (scores_json.parent / fid / 'report/logs').glob('*/estimate.tum'), None
        )
        if v3_tum is None:
            print('FAIL: v3 estimate.tum not found', flush=True)
            sys.exit(2)

        # --- Byte-exact diff ---
        result = subprocess.run(['diff', str(prod_tum), str(v3_tum)], capture_output=True)
        if result.returncode == 0:
            print('PASS (byte-exact): diff exit code 0, max_abs_err = 0.0', flush=True)
        else:
            print(f'FAIL (diff exit code {result.returncode}):', flush=True)
            print(result.stdout.decode()[:2000], flush=True)
            # Numeric diff for diagnosis
            import numpy as np
            a = np.loadtxt(prod_tum)
            b = np.loadtxt(v3_tum)
            if a.shape == b.shape:
                mae = float(np.max(np.abs(a - b)))
                print(f'  max_abs_err = {mae:.6e}', flush=True)
            sys.exit(1)

        print(f'ATE: {r0.get("ate_full", r0.get("ate", "?")):.4f} m', flush=True)
        print('Parity check PASSED.', flush=True)


if __name__ == '__main__':
    main()
