#!/usr/bin/env python3
"""Build and run fixed-scale and temporal-correlation GT diagnostics.

Default mode launches a detached, resumable foreground worker and returns its
PID. No datasets are materialized: the screen's cached 24-flight archive set is
used after artifact and byte provenance checks.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
EECS = Path('/data/backups/rganapa/Sebastian/eecs116_projects')
S = Path('/data/backups/rganapa/Sebastian')
G = S / 'gen3'
MANIFEST = G / 'research/round4_20261127/strong/screen_manifest.json'
BASE = G / 'agents/anchors/builds/snace6e1/solution.wasm'
BASEFLAGS = (G / 'agents/anchors/builds/snace6e1/flags.txt').read_text().strip()
BUILD = G / 'research/i3/tools/mk.py'
BUILDROOT = G / 'research/i3/builds'
PY = S / 'venv-teacher/bin/python'
CAPACITY = STAGE / 'storage/capacity_gate.py'
SCREEN = STAGE / 'translation_screen'
BASELINE_SCORE = STAGE / 'small_cnn/evals/screen/baseline-1a169f28/scores.json'
OR0_HASH = '1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'
ARMS = ('scale_m05', 'scale_p05', 'scale_m10', 'scale_p10', 'white05', 'ar1_tau1')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    os.replace(temp, path)


def load_valid_score(path: Path, expected_n: int):
    data = json.loads(path.read_text())
    rows = data['rows']
    if len(rows) != expected_n or any(not r.get('completed') or r.get('failure') or
                                       r.get('ate_full') is None or r.get('filled_full', 0)
                                       for r in rows):
        raise RuntimeError(f'incomplete cached/produced score {path}')
    return data, rows


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--foreground', action='store_true', help='run in this process (worker mode)')
    a = p.parse_args()
    if not a.foreground:
        log = (HERE / 'worker.log').open('ab', buffering=0)
        proc = subprocess.Popen([str(PY), str(Path(__file__).resolve()), '--foreground'],
                                cwd=HERE, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True,
                                close_fds=True)
        log.close()
        st = {'status': 'launched', 'pid': proc.pid, 'launched_utc_epoch': time.time(),
              'scope': 'screen cohort 24; cached archives only; diagnostic GT; no training/GPU/hidden evaluation'}
        atomic(HERE / 'status.json', st)
        atomic(HERE / 'launch_receipt.json', st)
        print(json.dumps(st, indent=2))
        return

    lock = (HERE / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    st_path = HERE / 'status.json'
    prior = json.loads(st_path.read_text()) if st_path.exists() else {}
    if prior.get('status') == 'complete':
        print('already complete')
        return
    st = {**prior, 'status': 'running', 'pid': os.getpid(), 'started': prior.get('started', time.time()),
          'scope': '24-flight screen cohort; OR_RT_EV=10 / OR_RT_SPAN=10; diagnostic GT only',
          'arms': prior.get('arms', {})}
    atomic(st_path, st)
    try:
        # Fail closed on missing numerical dependencies and shared storage gate.
        subprocess.run([str(PY), '-c', 'import numpy; print(numpy.__version__)'], check=True,
                       cwd=HERE, stdout=(HERE / 'preflight_numpy.log').open('w'),
                       stderr=subprocess.STDOUT, timeout=30)
        subprocess.run([str(PY), str(CAPACITY), 'check'], check=True, cwd=STAGE,
                       stdout=(HERE / 'capacity_gate.log').open('w'),
                       stderr=subprocess.STDOUT, timeout=30)
        os.environ.update(VIOBENCH_PNG_CACHE='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        sys.path.insert(0, str(EECS))
        from research.single_model import run_variant as rv
        from generate_source import generate

        manifest = json.loads(MANIFEST.read_text())
        if len(manifest) != 24:
            raise RuntimeError('screen manifest is not exactly 24 flights')
        cached, base_rows = load_valid_score(BASELINE_SCORE, 24)
        if cached.get('guest', {}).get('sha256') != OR0_HASH or cached.get('guest', {}).get('video') is not False:
            raise RuntimeError('cached baseline WASM/evaluator provenance mismatch')
        screen_state = json.loads((SCREEN / 'status.json').read_text())
        if screen_state.get('control_identity_gate') != 'exact ATE on 24/24':
            raise RuntimeError('screen control identity receipt missing')
        archives = {Path(x).name: Path(x) for x in cached['guest']['archives']}
        if set(archives) != {Path(x['source']).name for x in manifest}:
            raise RuntimeError('cached baseline archive set differs from screen manifest')
        for row in manifest:
            original = Path(row['source']).resolve()
            if not original.exists() or sha(original) != sha(archives[original.name]):
                raise RuntimeError(f'cached baseline archive bytes fail verification: {original.name}')
        pool = HERE / 'pool'
        pool.mkdir(exist_ok=True)
        for item in pool.iterdir():
            if item.is_symlink() or item.is_file(): item.unlink()
        for row in manifest:
            (pool / Path(row['source']).name).symlink_to(Path(row['source']).resolve())
        atomic(HERE / 'cohort_manifest.json', manifest)
        st['cohort_receipt'] = {'n': 24, 'manifest_sha256': sha(MANIFEST),
                                'baseline_score': str(BASELINE_SCORE), 'baseline_wasm_sha256': OR0_HASH,
                                'archive_bytes_verified': True,
                                'control_identity_in_screen': screen_state['control_identity_gate']}
        atomic(st_path, st)

        # Generate/build active-off artifact and require exact original baseline hash.
        src0, meta0 = generate('white05')
        src0_path = HERE / 'source_activeoff.c'
        src0_path.write_text(src0)
        off_name = 's1bias_activeoff'
        off_flags = BASEFLAGS
        (HERE / 'activeoff.build.log').write_text('')
        with (HERE / 'activeoff.build.log').open('w') as log:
            subprocess.run([str(PY), str(BUILD), off_name, off_flags, str(src0_path)],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
        activeoff = BUILDROOT / off_name / 'solution.wasm'
        if sha(activeoff) != OR0_HASH:
            raise RuntimeError(f'OR=0 byte identity failed: {sha(activeoff)}')
        st['or0_gate'] = {'sha256': sha(activeoff), 'expected': OR0_HASH,
                          'source_sha256': meta0['source_sha256'], 'verified': True}
        atomic(st_path, st)

        # Build each intervention from generated source with declared covariance.
        builds = {}
        for arm in ARMS:
            source, meta = generate(arm)
            source_path = HERE / f'source_{arm}.c'
            source_path.write_text(source)
            defines = {'scale_m05': 'S1_FIXED_SCALE=-0.05', 'scale_p05': 'S1_FIXED_SCALE=0.05',
                       'scale_m10': 'S1_FIXED_SCALE=-0.10', 'scale_p10': 'S1_FIXED_SCALE=0.10',
                       'white05': 'S1_NOISE_MODE=2', 'ar1_tau1': 'S1_NOISE_MODE=1 S1_TAU_SECONDS=1.0'}[arm]
            flags = (BASEFLAGS + ' OR=1 OR_RT_ON=1 OR_RT=0.05 OR_NK=1 OR_NT=0 '
                     'OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002 ' + defines)
            build_name = 's1bias_' + arm
            with (HERE / f'{build_name}.build.log').open('w') as log:
                subprocess.run([str(PY), str(BUILD), build_name, flags, str(source_path)],
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
            wasm = BUILDROOT / build_name / 'solution.wasm'
            if not wasm.is_file(): raise RuntimeError(f'missing build {wasm}')
            builds[arm] = {'wasm': str(wasm), 'wasm_sha256': sha(wasm), 'source_sha256': meta['source_sha256'],
                           'flags': flags, 'meta': meta}
            atomic(HERE / f'{build_name}.receipt.json', builds[arm])
        st['builds'] = {k: {q: v[q] for q in ('wasm', 'wasm_sha256', 'source_sha256', 'flags')} for k, v in builds.items()}
        atomic(st_path, st)

        # Use one cached flight per class for math/diagnostic and active-off identity.
        first_by_class = []
        for cls in ('room', 'warehouse', 'forest'):
            first_by_class.append(next(r for r in manifest if r['cls'] == cls))
        smoke_pool = HERE / 'preflight_pool'
        smoke_pool.mkdir(exist_ok=True)
        for item in smoke_pool.iterdir():
            if item.is_symlink() or item.is_file(): item.unlink()
        for row in first_by_class:
            (smoke_pool / Path(row['source']).name).symlink_to(Path(row['source']).resolve())
        preflight = {}
        for arm in ARMS:
            score = rv.run_guest_fast(Path(builds[arm]['wasm']), smoke_pool, HERE / 'runs', workers=1,
                                      name='s1bias_preflight_' + arm)
            data, rows = load_valid_score(score, 3)
            if data.get('guest', {}).get('sha256') != builds[arm]['wasm_sha256']:
                raise RuntimeError(f'{arm} preflight guest hash mismatch')
            diag = parse_diagnostics(score)
            if diag['attempted'] == 0 or diag['bad_clone_map']:
                raise RuntimeError(f'{arm} intervention did not produce valid measurements: {diag}')
            for episode in diag['episodes']:
                for event in episode['events']:
                    if event['actual_age'] <= 0 or abs(event['time_seconds']-event['frame']*0.05) > 1e-6:
                        raise RuntimeError(f'{arm} event time/clone math check failed: {event}')
                    if arm.startswith('scale_') and any(abs(v) > 1e-12 for v in event['actual_residual_noise_m']):
                        raise RuntimeError(f'{arm} fixed-scale arm included additive noise')
            preflight[arm] = {'score': str(score), 'n': len(rows), 'diagnostics': diag,
                              'episodes': {r['episode']: r['ate_full'] for r in rows}}
        # Run active-off artifact on the same three cached flights and compare to
        # cached original-baseline ATEs before any 24-flight intervention run.
        off_score = rv.run_guest_fast(activeoff, smoke_pool, HERE / 'runs', workers=1,
                                      name='s1bias_preflight_activeoff')
        off_data, off_rows = load_valid_score(off_score, 3)
        if off_data.get('guest', {}).get('sha256') != OR0_HASH:
            raise RuntimeError('active-off preflight guest hash mismatch')
        base_three = {r['episode']: r for r in base_rows if r['episode'] in {x['episode'] for x in off_rows}}
        off_by = {r['episode']: r for r in off_rows}
        if set(base_three) != set(off_by) or any(base_three[k]['ate_full'] != off_by[k]['ate_full'] for k in off_by):
            raise RuntimeError('active-off preflight exact ATE identity failed')
        st['preflight'] = {'interventions': preflight,
                           'activeoff': {'score': str(off_score), 'n': 3, 'exact_cached_baseline_ate': True}}
        # Exact control comes from the existing frozen current-baseline control score.
        screen_control = json.loads((Path(screen_state['arms']['control']['score'])).read_text())
        crows = screen_control['rows']
        if len(crows) != 24 or screen_state['arms']['control']['wasm_sha256'] == '':
            raise RuntimeError('screen control score invalid')
        baseline_by = {r['episode']: r for r in base_rows}
        control_by = {r['episode']: r for r in crows}
        if set(baseline_by) != set(control_by) or any(baseline_by[k]['ate_full'] != control_by[k]['ate_full'] for k in baseline_by):
            raise RuntimeError('screen current-hook active-off control ATE identity failed')
        st['active_off_identity_gate'] = 'screen cached control matches baseline ATE exactly on 24/24'
        atomic(st_path, st)

        # Resume each arm from a complete score with exactly this cohort and guest.
        for arm in ARMS:
            old = st['arms'].get(arm, {})
            score_path = Path(old['score']) if old.get('score') else None
            if score_path and score_path.exists():
                data, rows = load_valid_score(score_path, 24)
                if data.get('guest', {}).get('sha256') != builds[arm]['wasm_sha256']:
                    raise RuntimeError(f'{arm} resumable score guest hash mismatch')
            else:
                st['active_arm'] = arm
                atomic(st_path, st)
                score_path = rv.run_guest_fast(Path(builds[arm]['wasm']), pool, HERE / 'runs', workers=2,
                                               name='s1bias_' + arm)
                data, rows = load_valid_score(score_path, 24)
            if set(Path(x).name for x in data['guest']['archives']) != {Path(x['source']).name for x in manifest}:
                raise RuntimeError(f'{arm} evaluated a different archive cohort')
            base = {r['episode']: r for r in base_rows}
            var = {r['episode']: r for r in rows}
            if set(base) != set(var): raise RuntimeError(f'{arm} episode pairing mismatch')
            deltas = {k: var[k]['ate_full']-base[k]['ate_full'] for k in base}
            diagnostics = parse_diagnostics(score_path)
            control_ages = screen_state['arms']['control']['diagnostics']
            changed = {}
            for episode in diagnostics['episodes']:
                prior_diag = control_ages.get(episode['episode'])
                if not prior_diag:
                    raise RuntimeError(f'missing current-control age receipt for {episode["episode"]}')
                changed[episode['episode']] = {
                    'changed': episode['actual_age_histogram'] != prior_diag['actual_age_histogram'],
                    'control_actual_age_histogram': prior_diag['actual_age_histogram'],
                    'arm_actual_age_histogram': episode['actual_age_histogram']}
            diagnostics['schedule_pair_changes_due_to_feedback'] = changed
            st['arms'][arm] = {'score': str(score_path), 'n': 24, 'wasm_sha256': builds[arm]['wasm_sha256'],
                               'meta': builds[arm]['meta'], 'diagnostics': diagnostics,
                               'mean_ate': sum(r['ate_full'] for r in rows)/24,
                               'baseline_mean_ate': sum(r['ate_full'] for r in base_rows)/24,
                               'paired_delta_mean': sum(deltas.values())/24,
                               'paired_deltas': deltas,
                               'actual_age_histogram': diagnostics['actual_age_histogram'],
                               'schedule_pair_changes_due_to_feedback': changed}
            st['status'] = 'running'
            atomic(st_path, st)
        st.update(status='complete', finished=time.time(),
                  interpretation='GT-only measurement-bias/correlation diagnostics; no accuracy promotion claim')
    except BaseException as exc:
        st.update(status='failed', error=repr(exc), updated=time.time())
        raise
    finally:
        atomic(st_path, st)


def parse_diagnostics(score: Path):
    import re
    rows = json.loads(score.read_text())['rows']
    ev = 0; tries = 0; badmap = 0; hist = [0] * 64; samples = []
    for row in rows:
        logs = list((score.parent / row['episode'] / 'report/logs').glob('*/stderr.txt'))
        event_rows, summaries, rt_rows = [], [], []
        for f in logs:
            txt = f.read_text(errors='replace')
            event_rows.extend(re.findall(r'^S1BIAS_EVT (\d+) (\d+) (\d+) ([-+\deE.]+) ([-+\deE.]+) ([-+\deE.]+) ([-+\deE.]+) ([-+\deE.]+) ([-+\deE.]+) ([-+\deE.]+)$', txt, re.M))
            summaries.extend(re.findall(r'^S1BIAS_SUM .*$', txt, re.M))
            rt_rows.extend(re.findall(r'^S1RT (\d+) (\d+) (\d+)((?: \d+){64})$', txt, re.M))
        if not summaries or not rt_rows: raise RuntimeError(f'missing event/attempt diagnostics for {row["episode"]}')
        diag = rt_rows[0]
        attempted, accepted, bad = map(int, diag[:3]); local_hist = [int(q) for q in diag[3].split()]
        tries += attempted; badmap += bad
        for i,n in enumerate(local_hist): hist[i] += n
        ev += len(event_rows)
        samples.append({'episode': row['episode'], 'attempted': attempted, 'accepted': accepted,
                        'bad_clone_map': bad, 'actual_age_histogram': local_hist,
                        'events': [{'frame': int(q[0]), 'reference_frame': int(q[1]), 'actual_age': int(q[2]),
                                    'actual_scale': float(q[3]), 'true_displacement_norm': float(q[4]),
                                    'assumed_sigma_m': float(q[5]), 'actual_residual_noise_m': [float(q[6]), float(q[7]), float(q[8])],
                                    'time_seconds': float(q[9])} for q in event_rows]})
        if attempted != accepted or bad != 0 or sum(local_hist) != attempted:
            raise RuntimeError(f'invalid clone/event diagnostic {row["episode"]}: {diag}')
    return {'attempted': tries, 'event_count': ev, 'bad_clone_map': badmap,
            'actual_age_histogram': hist, 'schedule_pair_changes_due_to_feedback': True,
            'schedule_pair_changes_due_to_feedback_note': 'Selected clone age is evaluated from each arm trajectory; per-flight actual event and age records are included.',
            'episodes': samples}


if __name__ == '__main__':
    main()
