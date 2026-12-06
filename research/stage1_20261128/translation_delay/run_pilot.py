#!/usr/bin/env python3
"""Resumable one-warehouse correctness pilot for exact-endpoint delayed factors."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EECS = Path('/data/backups/rganapa/Sebastian/eecs116_projects')
S = Path('/data/backups/rganapa/Sebastian')
G = S / 'gen3'
PY = S / 'venv-teacher/bin/python'
MK = G / 'research/i3/tools/mk.py'
BUILD = G / 'research/i3/builds'
BASE = G / 'agents/anchors/builds/snace6e1/solution.wasm'
FLAGS = (G / 'agents/anchors/builds/snace6e1/flags.txt').read_text().strip()
MANIFEST = G / 'research/round4_20261127/strong/screen_manifest.json'
WAREHOUSE = 's3v3va-wa-9300305'
EXPECTED_BASE = '1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(obj):
    tmp = ROOT / 'status.json.tmp'
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(ROOT / 'status.json')


def build(name, source, defines):
    d = BUILD / name
    target = d / 'solution.wasm'
    flags = FLAGS + ' ' + defines
    if (not target.exists() or not (d / 'flags.txt').exists()
            or (d / 'flags.txt').read_text().strip() != flags
            or not (d / 'src/solution.c').exists()
            or sha(d / 'src/solution.c') != sha(source)):
        with (ROOT / f'{name}.build.log').open('w') as log:
            subprocess.run([str(PY), str(MK), name, flags, str(source)], stdout=log,
                           stderr=subprocess.STDOUT, timeout=1800, check=True)
    return target


def main():
    import fcntl
    lock = (ROOT / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    st = json.loads((ROOT / 'status.json').read_text()) if (ROOT / 'status.json').exists() else {}
    if st.get('status') == 'pilot_complete':
        print('pilot already complete')
        return
    st.update(status='pilot_running', pid=os.getpid(), started=time.time(),
              scope='single warehouse correctness pilot; delays 0/1/2/4 frames; relative sigma 0 or 5% plus 2 mm; AR tau 1/2 seconds; common scale 10%',
              pilot_episode=WAREHOUSE, arms=st.get('arms', {}))
    atomic(st)
    try:
        if sha(BASE) != EXPECTED_BASE:
            raise RuntimeError('immutable baseline hash changed')
        manifest = json.loads(Path(MANIFEST).read_text())
        row = next(x for x in manifest if Path(x['source']).stem == WAREHOUSE)
        pool = ROOT / 'pilot_pool'
        pool.mkdir(exist_ok=True)
        target = pool / Path(row['source']).name
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(Path(row['source']).resolve())
        from hashlib import sha256
        source_sha = '8e946e63bf7c9e008bf3e3e68d43978bbada3041c24c3f02d067074e43df8537'
        if sha(S / 'tmp/stage1_relative_translation.c') != source_sha:
            raise RuntimeError('frozen relative-translation input source changed')
        for delay in (0, 1, 2, 4):
            subprocess.run([str(PY), str(ROOT / 'generate_source.py'), '--delay', str(delay)],
                           timeout=60, check=True, stdout=subprocess.DEVNULL)
            src = ROOT / f'source_delay{delay}.c'
            if sha(src) != json.loads(src.with_suffix('.json').read_text())['source_sha256']:
                raise RuntimeError(f'delay-{delay} generated source hash mismatch')
        os.environ.update(VIOBENCH_PNG_CACHE='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        sys.path.insert(0, str(EECS))
        from research.single_model import run_variant as rv

        # The baseline and inert active harness are required controls. This script
        # only launches them if no complete result is already present.
        controls = [('anchor', BASE, None), ('inert_control', None, 'OR=1 OR_RT_ON=0')]
        for name, wasm, defines in controls:
            score = ROOT / 'runs' / f'{name}-cached' / 'scores.json'
            if name == 'inert_control':
                wasm = build('s1td_inert_control', ROOT / 'source_delay4.c', defines)
            prior = st.get('arms', {}).get(name, {}).get('score')
            if prior and Path(prior).exists():
                score = Path(prior)
            if score.exists():
                data = json.loads(score.read_text())
                if data.get('guest', {}).get('sha256') == sha(wasm):
                    rows = data.get('rows', [])
                    if len(rows) != 1 or rows[0].get('error') or rows[0].get('ate_full') is None or rows[0].get('filled_full', 0):
                        raise RuntimeError(f'{name} cached warehouse result is incomplete')
                    st['arms'][name] = {'score': str(score), 'wasm_sha256': sha(wasm), 'ate': rows[0]['ate_full'], 'cached': True}
                    continue
            score = rv.run_guest_fast(wasm, pool, ROOT / 'runs', workers=2, name='s1td_' + name)
            data = json.loads(score.read_text())
            if data['guest']['sha256'] != sha(wasm):
                raise RuntimeError(f'{name} guest hash mismatch')
            rows = data['rows']
            if len(rows) != 1 or rows[0].get('error') or rows[0].get('ate_full') is None or rows[0].get('filled_full', 0):
                raise RuntimeError(f'{name} incomplete warehouse result')
            st['arms'][name] = {'score': str(score), 'wasm_sha256': sha(wasm), 'ate': rows[0]['ate_full']}
            atomic(st)
        if st['arms']['anchor']['ate'] != st['arms']['inert_control']['ate']:
            raise RuntimeError('inert-control exact ATE identity failed')
        st['off_identity_gate'] = 'exact warehouse ATE'

        # Build and evaluate the 16 planned noise/delay combinations, sequentially.
        for delay in (0, 1, 2, 4):
            source = ROOT / f'source_delay{delay}.c'
            for rel_sigma in (0.0, 0.05):
                for tau in (1.0, 2.0):
                    arm = f'd{delay}_r{int(rel_sigma*100):02d}_tau{int(tau)}'
                    name = 's1td_' + arm
                    defs = f'OR=1 OR_RT_ON=1 OR_RT={rel_sigma:.2f} OR_RT_ABS=0.002 OR_SCALE=0.10 OR_TAU={tau:.1f} OR_NK=1 OR_NT=0'
                    wasm = build(name, source, defs)
                    score = rv.run_guest_fast(wasm, pool, ROOT / 'runs', workers=2, name=name)
                    data = json.loads(score.read_text())
                    if data['guest']['sha256'] != sha(wasm):
                        raise RuntimeError(f'{arm} guest hash mismatch')
                    rows = data['rows']
                    if len(rows) != 1 or rows[0].get('error') or rows[0].get('ate_full') is None or rows[0].get('filled_full', 0):
                        raise RuntimeError(f'{arm} incomplete warehouse result')
                    stderr_files = list((score.parent / WAREHOUSE / 'report/logs').glob('*/stderr.txt'))
                    logs = '\n'.join(p.read_text(errors='replace') for p in stderr_files)
                    ev = [(int(a), int(b), int(c), int(d), int(e)) for a,b,c,d,e in re.findall(r'S1RTE (\d+) (\d+) (\d+) (\d+) (\d+) ', logs)]
                    applied = [(int(a), int(b), int(c), int(d), int(e)) for a,b,c,d,e in re.findall(r'S1RTAPPLY (\d+) (\d+) (\d+) (\d+) (\d+)', logs)]
                    dropped = re.findall(r'S1RTDROP (\d+) (\d+) (\d+) (\d+)', logs)
                    summaries = re.findall(r'S1RTFIX (\d+) (\d+) (\d+) (\d+) (\d+)', logs)
                    if not summaries:
                        raise RuntimeError(f'{arm} missing fixed-lag summary')
                    if any(delivery < event + delay for event, _, _, delivery, _ in ev):
                        raise RuntimeError(f'{arm} noncausal delivery timestamp')
                    if any(b <= a for _, a, b, _, _ in ev):
                        raise RuntimeError(f'{arm} invalid or non-exact endpoint raw frame order')
                    pending = re.findall(r'S1RTPENDING (\d+) (\d+) (\d+) (\d+)', logs)
                    if len(applied) + len(dropped) + len(pending) != len(ev):
                        raise RuntimeError(f'{arm} event accounting mismatch: {len(ev)} generated, {len(applied)} applied, {len(dropped)} dropped, {len(pending)} pending at episode end')
                    n_evt, n_acc, n_miss, n_over, n_pending = map(int, summaries[-1])
                    if n_evt != len(ev) or n_miss != len(dropped) or n_over or n_pending != len(pending):
                        raise RuntimeError(f'{arm} summary mismatch/queue overflow')
                    st['arms'][arm] = {
                        'score': str(score), 'wasm_sha256': sha(wasm), 'ate': rows[0]['ate_full'],
                        'relative_sigma': rel_sigma, 'absolute_sigma_m': 0.002,
                        'ar_tau_seconds': tau, 'persistent_scale_sigma': 0.10,
                        'filter_assumed_covariance': 'diag((rel_sigma*norm(d)+0.002)^2 I), temporally white',
                        'true_noise_covariance': 'per-axis stationary AR(1), event rho=exp(-dt_seconds/tau), scaled by current sigma; common multiplicative episode scale',
                        'events': [{'event_frame': x[0], 'reference_raw_frame': x[1], 'current_raw_frame': x[2], 'due_frame': x[3], 'clone_frame_separation': x[4]} for x in ev],
                        'applied_count': len(applied), 'dropped_exact_endpoint_count': len(dropped),
                        'pending_at_episode_end_count': len(pending),
                        'applied_pairs': applied, 'dropped_pairs': dropped, 'pending_at_episode_end': pending,
                    }
                    st['active_arm'] = arm
                    atomic(st)
        st.update(status='pilot_complete', finished=time.time(),
                  next_gate='review exact endpoint retention, causal delivery and pilot outcomes before any balanced screen')
        st.pop('error', None)
    except BaseException as exc:
        st.update(status='failed', error=repr(exc), updated=time.time())
        raise
    finally:
        atomic(st)


if __name__ == '__main__':
    main()
