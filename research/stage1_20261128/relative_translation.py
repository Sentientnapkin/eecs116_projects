"""Isolated current-baseline, zero-latency relative-body-translation oracle pilot.

Diagnostic GT only. Three balanced flights; no automatic confirmation or training.
Injected noise is per-axis sigma = relative_sigma*true_displacement + 2 mm.
Camera translation models require an additional measured-rotation/lever-arm adapter.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'relative_translation'
S = Path('/data/backups/rganapa/Sebastian')
G = S / 'gen3'
EECS = S / 'eecs116_projects'
OLD = G / 'research/round4_20261127/strong/r4_strong_clone_oracle.c'
BUILD = G / 'research/i3/tools/mk.py'
PY = S / 'venv-teacher/bin/python'
BASE = (G / 'agents/anchors/builds/snace6e1/flags.txt').read_text().strip()
EXPECTED = '1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'


def atomic(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def jacobian_gate():
    def exp_so3(w):
        x, y, z = w
        k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        a = np.linalg.norm(w)
        if a < 1e-8:
            return np.eye(3) + k + 0.5 * k @ k
        return np.eye(3) + np.sin(a) / a * k + (1 - np.cos(a)) / (a*a) * k @ k
    rng = np.random.default_rng(116)
    maximum = 0.0
    for _ in range(40):
        r = exp_so3(rng.normal(size=3))
        p, pc = rng.normal(size=(2, 3))
        h = r.T @ (p - pc)
        x, y, z = h
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        analytic = np.hstack([r.T, -r.T, skew])
        eps = 1e-6
        numeric = np.zeros((3, 9))
        for j in range(9):
            e = np.eye(3)[j % 3] * eps
            if j < 3:
                hp, hm = r.T @ (p + e - pc), r.T @ (p - e - pc)
            elif j < 6:
                hp, hm = r.T @ (p - pc - e), r.T @ (p - pc + e)
            else:
                hp = (r @ exp_so3(e)).T @ (p - pc)
                hm = (r @ exp_so3(-e)).T @ (p - pc)
            numeric[:, j] = (hp - hm) / (2 * eps)
        maximum = max(maximum, float(np.max(np.abs(numeric - analytic))))
    if maximum > 2e-8:
        raise RuntimeError(f'Jacobian failure {maximum}')
    return {'samples': 40, 'maximum_absolute_error': maximum,
            'rotation_convention': 'right perturbation of reference body-to-world R',
            'measurement': 'R_reference.T @ (p_current-p_reference)'}


def source():
    text = OLD.read_text()
    # All changes disappear under OR=0. Existing fixed clone-ID/raw-frame mapping retained.
    text = text.replace('static long or_cadds, or_cmap_bad;',
                        'static long or_cadds, or_cmap_bad; static long s1_rt_try, s1_rt_ok, s1_rt_bad, s1_rt_age[64];')
    needle = '        int c = or_clone_age(OR_RT_SPAN);'
    assert text.count(needle) == 1
    text = text.replace(needle, needle + '\n        if(c>=0 && (or_cfr[clones[c].id & 1023]<0 || or_k-or_cfr[clones[c].id & 1023]<=0)) { s1_rt_bad++; c=-1; }')
    needle = '            or_upd(r, 3, sd);'
    assert text.count(needle) == 1
    text = text.replace(needle, '            s1_rt_try++; int age=or_k-kc; s1_rt_age[age<63?age:63]++; s1_rt_ok += or_upd(r, 3, sd);')
    needle = '    or_k = 0; or_i = -1;'
    assert needle in text
    text = text.replace(needle, '    s1_rt_try=s1_rt_ok=s1_rt_bad=0; memset(s1_rt_age,0,sizeof s1_rt_age);\n' + needle)
    needle = '            fprintf(stderr, "\\nORV'
    assert text.count(needle) == 1
    text = text.replace(needle, '            fprintf(stderr,"\\nS1RT %ld %ld %ld",s1_rt_try,s1_rt_ok,s1_rt_bad); for(int ai=0;ai<64;ai++) fprintf(stderr," %ld",s1_rt_age[ai]); fprintf(stderr,"\\n");\n' + needle)
    path = S / 'tmp/stage1_relative_translation.c'
    path.write_text(text)
    return path


def build(name, defines, src):
    dest = G / 'research/i3/builds' / name / 'solution.wasm'
    # Unique names owned by this script. Rebuilds ensure stale artifacts cannot pass silently.
    with (OUT / (name + '.build.log')).open('w') as log:
        subprocess.run([str(PY), str(BUILD), name, BASE + ' ' + defines, str(src)],
                       stdout=log, stderr=subprocess.STDOUT, timeout=1800, check=True)
    return dest


def main():
    OUT.mkdir(exist_ok=True)
    import fcntl
    lock = (OUT / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    st = {'status': 'running', 'pid': os.getpid(), 'started': time.time(),
          'scope': '3-flight pilot, zero latency, body-relative displacement', 'arms': {}}
    atomic(OUT / 'status.json', st)
    try:
        st['jacobian_gate'] = jacobian_gate()
        src = source()
        st['source_sha256'] = hashlib.sha256(src.read_bytes()).hexdigest()
        wasm = build('s1rt_or0', '', src)
        if hashlib.sha256(wasm.read_bytes()).hexdigest() != EXPECTED:
            raise RuntimeError('disabled oracle byte identity failed')
        st['or0_hash_gate'] = EXPECTED
        atomic(OUT / 'status.json', st)
        os.environ.update(VIOBENCH_PNG_CACHE='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        sys.path.insert(0, str(EECS))
        from research.single_model import run_variant as rv
        manifest = json.loads((G / 'research/round4_20261127/strong/screen_manifest.json').read_text())
        selected = [next(r for r in manifest if r['cls'] == c) for c in ('room', 'warehouse', 'forest')]
        pool = OUT / 'pool'
        pool.mkdir(exist_ok=True)
        for r in selected:
            target = pool / Path(r['source']).name
            if not target.is_symlink():
                target.symlink_to(Path(r['source']).resolve())
        atomic(OUT / 'pilot_manifest.json', selected)
        arms = [('anchor', None), ('control', 'OR=1'),
                ('perfect', 'OR=1 OR_RT_ON=1 OR_RT=0 OR_NK=0'),
                ('white05', 'OR=1 OR_RT_ON=1 OR_RT=0.05 OR_NK=1 OR_NT=0'),
                ('white10', 'OR=1 OR_RT_ON=1 OR_RT=0.10 OR_NK=1 OR_NT=0')]
        for name, defs in arms:
            wasm = G / 'agents/anchors/builds/snace6e1/solution.wasm' if defs is None else build('s1rt_' + name, defs + ' OR_RT_EV=10 OR_RT_SPAN=10 OR_RT_ABS=0.002', src)
            st['active_arm'] = name
            atomic(OUT / 'status.json', st)
            score = rv.run_guest_fast(wasm, pool, OUT / 'runs', workers=2, name='s1rt_' + name)
            rows = json.loads(score.read_text())['rows']
            if len(rows) != 3 or any(r.get('error') or r.get('ate_full') is None or r.get('filled_full', 0) for r in rows):
                raise RuntimeError('incomplete/failing pilot ' + name)
            detail = {}
            for row in rows:
                diag = None
                for log in (score.parent / row['episode'] / 'report/logs').glob('*/stderr.txt'):
                    found = re.search(r'S1RT (\d+) (\d+) (\d+)((?: \d+){64})', log.read_text(errors='replace'))
                    if found:
                        diag = {'attempted': int(found[1]), 'accepted': int(found[2]), 'bad_clone_map': int(found[3]),
                                'actual_age_histogram': [int(v) for v in found[4].split()]}
                if name not in ('anchor', 'control') and (not diag or not diag['attempted'] or diag['bad_clone_map']):
                    raise RuntimeError('missing/invalid translation interventions ' + row['episode'])
                detail[row['episode']] = {'ate': row['ate_full'], 'diagnostics': diag}
            st['arms'][name] = {'mean_ate': sum(r['ate_full'] for r in rows) / 3, 'episodes': detail, 'scores': str(score)}
            if name == 'control':
                a, b = st['arms']['anchor']['episodes'], detail
                if {k: v['ate'] for k, v in a.items()} != {k: v['ate'] for k, v in b.items()}:
                    raise RuntimeError('active-harness/off exact ATE identity failed')
                st['off_identity_gate'] = '3/3 exact ATE'
            atomic(OUT / 'status.json', st)
        st['status'] = 'pilot_complete'
        st['next_gate'] = 'Review pilot and noise model; no automatic full screen, latency not yet implemented'
    except BaseException as exc:
        st.update(status='failed', error=repr(exc))
        raise
    finally:
        st['updated'] = time.time()
        atomic(OUT / 'status.json', st)


if __name__ == '__main__':
    main()
