"""Read-only Stage 1 provenance, evaluation overlap, and storage audit."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S = Path('/data/backups/rganapa/Sebastian')


def atomic(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def main():
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    baseline = Path(manifest['baseline']['artifact'])
    digest = hashlib.sha256(baseline.read_bytes()).hexdigest()
    if digest != manifest['baseline']['sha256']:
        raise RuntimeError('baseline artifact hash mismatch')
    cohorts = {}
    for name in ('screen', 'confirmation'):
        rows = json.loads(Path(manifest['evaluation'][name]).read_text())
        ids = [r['id'] for r in rows]
        if len(ids) != 24 or len(set(ids)) != 24:
            raise RuntimeError('invalid cohort')
        if any(not Path(r['source']).exists() for r in rows):
            raise RuntimeError('missing episode source')
        cohorts[name] = {'ids': ids, 'by_class': {
            c: sum(r['cls'] == c for r in rows)
            for c in ('room', 'warehouse', 'forest')},
            'archive_bytes': sum(Path(r['source']).stat().st_size for r in rows)}
    overlap = sorted(set(cohorts['screen']['ids']) & set(cohorts['confirmation']['ids']))
    if overlap:
        raise RuntimeError('episode overlap')
    result = {'baseline_sha256': digest, 'cohorts': cohorts,
              'episode_overlap': overlap,
              'scene_separation': 'NOT guaranteed: previous audit established shared scenes',
              'storage': {}, 'new_dataset_downloads_allowed': False,
              'storage_accounting': 'allocated bytes, no symlink following; broad roots include non-dataset files'}
    # Non-overlapping roots: conservative accounting, never remove files here.
    paths = [S / x for x in ('gen', 'gen3', 'hf', 'tmp') if (S / x).exists()]
    for path in paths:
        try:
            proc = subprocess.run(['du', '-sk', str(path)], capture_output=True,
                                  text=True, timeout=180, check=True)
            result['storage'][str(path)] = int(proc.stdout.split()[0]) * 1024
        except (subprocess.SubprocessError, ValueError) as exc:
            result['storage'][str(path)] = {'error': type(exc).__name__}
        atomic(ROOT / 'infrastructure_status.json', result)
    known = [v for v in result['storage'].values() if isinstance(v, int)]
    result['storage_total_bytes_conservative'] = sum(known)
    complete = len(known) == len(paths)
    result['storage_audit_complete'] = complete
    result['new_dataset_downloads_allowed'] = complete and sum(known) < 600_000_000_000
    result['pid'] = os.getpid()
    atomic(ROOT / 'infrastructure_status.json', result)


if __name__ == '__main__':
    main()
