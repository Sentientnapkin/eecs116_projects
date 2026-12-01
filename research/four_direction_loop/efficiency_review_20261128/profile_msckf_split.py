#!/usr/bin/env python3
"""One-factor-free MSCKF attribution gate; no model behavior changes.

Default is PREPARE only. --run builds a uniquely named instrumented WASM,
checks exact trajectory/twist identity over the frozen six-flight 1,200-frame
panel, then profiles actual per-frame WASM fuel with at most two workers.
It does not touch the frozen anchor or submit a candidate.
"""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEN3 = Path('/data/backups/rganapa/Sebastian/gen3')
ANCHORS = GEN3 / 'agents/anchors'
FUEL = GEN3 / 'research/round4_20261127/fuel'
SOURCE = FUEL / 'r4_fuel_fullprof.c'  # already instrumented fullprof source, not baseline
NAME = 'r4_fuel_fullprof_msckf_split_v2_20261128'
BUILD = ANCHORS / 'builds' / NAME
OUT = HERE / 'results_retry'
PYTHON = Path('/data/backups/rganapa/Sebastian/venv-teacher/bin/python')
RUNNER = GEN3 / 'research/i1/prof_run.py'
IDENTITY = FUEL / 'trajectory_gate.py'
BASELINE = ANCHORS / 'builds/snace6e1/solution.wasm'


def generated_source() -> str:
    text = SOURCE.read_text()
    # ITER_UPD=1 uses the compact preprocessor ELSE implementation. Instrument
    # that active function (the first/iterated body would be dead in production).
    start = text.index('\n#else\nstatic void msckf_update(Obs *batch, int nbatch) {') + len('\n#else\n')
    end = text.index('\n#endif', start)
    body = text[start:end]
    needle = 'int k = build_rows(batch, nbatch);'
    if body.count(needle) != 1: raise RuntimeError('expected active build_rows site for ITER_UPD=1')
    body = body.replace(needle, '#ifdef R4PROF\n    mark(40);\n#endif\n    ' + needle + '\n#ifdef R4PROF\n    mark(41);\n#endif')
    needle = 'if (k) update(rbig, Hbig, k, (PIXEL_STD / fx) * (PIXEL_STD / fx), INFINITY);'
    if body.count(needle) != 1: raise RuntimeError('expected active EKF update site for ITER_UPD=1')
    body = body.replace(needle, 'if (k) {\n#ifdef R4PROF\n        mark(42);\n#endif\n        update(rbig, Hbig, k, (PIXEL_STD / fx) * (PIXEL_STD / fx), INFINITY);\n#ifdef R4PROF\n        mark(43);\n#endif\n    }')
    return text[:start] + body + text[end:]


def run(cmd, *, env=None, timeout=1800):
    return subprocess.run(cmd, check=True, text=True, capture_output=True,
                          env=env, timeout=timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='store_true', help='build, identity-check, and profile the bounded panel')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    source_out = HERE / (NAME + '.c')
    source_text = generated_source()
    manifest = {'schema': 'msckf_split_profile.v1', 'mode': 'run' if args.run else 'prepare',
                'baseline_sha256': hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
                'source_sha256': hashlib.sha256(source_text.encode()).hexdigest(),
                'source_input': str(SOURCE), 'instrumented_output': str(source_out),
                'build_name': NAME, 'profile_ids': (FUEL / 'profile_ids.txt').read_text().splitlines(),
                'frames_per_flight': 1200, 'workers': 2,
                'marker_ids': {'41': 'build_rows fuel', '43': 'final EKF update fuel'},
                'limitations': 'Instrumentation-only; not an optimization candidate. Frozen production flags use ITER_UPD=1 and ITER_MAXF=0.'}
    if not args.run:
        print(json.dumps(manifest, indent=2)); return
    source_out.write_text(source_text)
    flags = (ANCHORS / 'builds/snace6e1/flags.txt').read_text().strip() + ' R4PROF=1'
    built = run([str(PYTHON), str(ANCHORS / 'mk.py'), NAME, flags, str(source_out)])
    (OUT / 'build.log').write_text(built.stdout + '\n' + built.stderr)
    wasm = BUILD / 'solution.wasm'
    if not wasm.is_file(): raise RuntimeError(f'missing built WASM: {wasm}')
    manifest['instrumented_wasm'] = str(wasm)
    manifest['instrumented_wasm_sha256'] = hashlib.sha256(wasm.read_bytes()).hexdigest()
    env = os.environ.copy(); env['MAXF'] = '1200'
    # Existing identity gate uses the frozen panel list and compares every pose/twist.
    ident = run([str(PYTHON), str(IDENTITY), str(wasm), str(OUT / 'identity.json')], env=env, timeout=7200)
    (OUT / 'identity.log').write_text(ident.stdout + '\n' + ident.stderr)
    identity = json.loads((OUT / 'identity.json').read_text())
    if identity.get('status') != 'pass': raise RuntimeError(f'instrumented identity gate failed: {identity}')
    flist = OUT / 'flights.txt'
    flist.write_text(''.join(str(FUEL / 'panel6' / (eid + '.zip')) + '\n' for eid in manifest['profile_ids']))
    profile = run([str(PYTHON), str(RUNNER), str(wasm), str(flist), str(OUT / 'frames'), '2'],
                  env=env, timeout=7200)
    (OUT / 'profile.log').write_text(profile.stdout + '\n' + profile.stderr)
    # prof_run.py stores seg[frame, mark-id], where row[41]/row[43] are the
    # costs between marks 40->41 and 42->43 respectively.
    import numpy as np
    totals = {}
    for eid in manifest['profile_ids']:
        p = OUT / 'frames' / (eid + '.npz')
        if not p.is_file(): raise RuntimeError(f'missing profile for {eid}')
        with np.load(p) as z:
            total = z['tot']; seg = z['seg']
            totals[eid] = {'frames': int(len(total)), 'peak_total_fuel': int(total.max()),
                           'mean_build_rows_fuel': float(seg[:, 41].mean()),
                           'p95_build_rows_fuel': float(np.percentile(seg[:, 41], 95)),
                           'mean_ekf_update_fuel': float(seg[:, 43].mean()),
                           'p95_ekf_update_fuel': float(np.percentile(seg[:, 43], 95))}
        if totals[eid]['frames'] != 1200: raise RuntimeError(f'{eid}: expected 1200 profiled frames')
    manifest['identity_gate'] = identity
    manifest['per_flight_fuel'] = totals
    manifest['status'] = 'complete'
    tmp = OUT / 'result.json.tmp'; tmp.write_text(json.dumps(manifest, indent=2) + '\n'); tmp.replace(OUT / 'result.json')
    print(json.dumps(manifest, indent=2))

if __name__ == '__main__': main()
