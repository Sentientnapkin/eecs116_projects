#!/usr/bin/env python3
"""Bounded v3 replay queue. Archives are staged one per worker and removed after use."""
import argparse, concurrent.futures, fcntl, hashlib, json, os, shutil, sys, tempfile, time, urllib.request
from pathlib import Path
from urllib.parse import quote

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
OUTPUT = Path(os.environ.get('V3_DATA_ROOT', H)).resolve()
os.environ.update(TMPDIR='/tmp', HF_HOME='/data/backups/rganapa/Sebastian/tmp/hf',
                  HF_DATASETS_CACHE='/data/backups/rganapa/Sebastian/tmp/hf',
                  VIOBENCH_SHARED_CACHE='/tmp/snace-v3-wasmtime-cache',
                  OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(H))
from research.single_model.run_variant import run_guest_fast
from export_post_a2 import build_v3_shard, write_v3_schema


def one(row, split):
    fid = row['id']
    locks = OUTPUT / 'v3_staging' / 'locks'
    locks.mkdir(parents=True, exist_ok=True)
    # Lock files are permanent: unlinking a lock file permits a second inode to
    # be locked while another process still holds the first one.
    with (locks / (split + '-' + fid + '.lock')).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'{split}/{fid} is already being processed')
        return one_locked(row, split)


def one_locked(row, split):
    fid = row['id']
    out = OUTPUT / 'post_a2_shards_v3' / split / (fid + '.npz')
    track = OUTPUT / 'track_shards_v3' / split / (fid + '.npz')
    if out.exists() and track.exists():
        return fid, 'cached'
    base = H / 'shards_v2' / split / (fid + '.npz')
    if not base.is_file():
        raise FileNotFoundError(base)
    staging = OUTPUT / 'v3_staging' / split
    staging.mkdir(parents=True, exist_ok=True)
    # Delete only a unique directory created by this invocation.
    work = Path(tempfile.mkdtemp(prefix=fid + '-', dir=staging))
    arc = work / (fid + '.zip')
    try:
        if split == 'val90':
            arc.symlink_to(H / 'val90_pool' / (fid + '.zip'))
        else:
            local = H.parent.parent.parent.parent / 'gen3/out/keep' / (fid + '.zip')
            if local.is_file():
                arc.symlink_to(local)
            else:
                tokenfile = Path.home() / '.cache/huggingface/token'
                token = tokenfile.read_text().strip() if tokenfile.exists() else ''
                headers = {'Authorization': 'Bearer ' + token} if token else {}
                url = 'https://huggingface.co/datasets/SentientNapkin/viobench-stage3/resolve/main/' + quote(row['path'])
                if not row.get('sha256'):
                    raise ValueError('training archive requires SHA256')
                partial = work / (fid + '.part')
                for attempt in range(1, 4):
                    try:
                        digest = hashlib.sha256()
                        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as response, partial.open('wb') as f:
                            while chunk := response.read(4 * 1024 * 1024):
                                digest.update(chunk)
                                f.write(chunk)
                        if digest.hexdigest() != row['sha256']:
                            raise ValueError('archive SHA256 mismatch')
                        partial.replace(arc)
                        break
                    except (OSError, ValueError) as exc:
                        partial.unlink(missing_ok=True)
                        if attempt == 3:
                            raise
                        print(json.dumps({'id': fid, 'download_attempt': attempt, 'error': str(exc)}), flush=True)
                        time.sleep(attempt * 2)
        episodes = work / 'episodes'
        episodes.mkdir(exist_ok=True)
        (episodes / arc.name).symlink_to(arc.resolve())
        score = run_guest_fast(H / 'v3_src/out/solution.wasm', episodes, work / 'runs', workers=1, name='v3')
        rows = json.loads(score.read_text())['rows']
        if len(rows) != 1 or not rows[0].get('completed') or rows[0].get('failure') or rows[0].get('filled_full', 0):
            raise RuntimeError(str(rows))
        logs = score.parent / fid / 'report/logs'
        est = next(logs.glob('*/estimate.tum'))
        log = next(logs.glob('*/stderr.txt'))
        build_v3_shard(fid, base, est, arc, log, out, track)
        return fid, 'ok'
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=['val90', 'train'], required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--limit', type=int)
    p.add_argument('--id', action='append', default=[])
    a = p.parse_args()
    if a.workers < 1 or a.workers > 8:
        p.error('workers must be 1..8')
    manifest = H / ('val90_manifest.json' if a.split == 'val90' else 'train384_manifest.json')
    rows = json.loads(manifest.read_text())['val' if a.split == 'val90' else 'train']
    if a.id:
        requested = set(a.id)
        rows = [r for r in rows if r['id'] in requested]
        if {r['id'] for r in rows} != requested:
            p.error('unknown flight ID')
    if a.limit is not None:
        rows = rows[:a.limit]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_v3_schema(OUTPUT)
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(one, row, a.split): row for row in rows}
        for n, f in enumerate(concurrent.futures.as_completed(futures), 1):
            row = futures[f]
            try:
                fid, status = f.result()
            except Exception as e:
                fid, status = row['id'], f'ERROR {type(e).__name__}: {e}'
                failures.append(fid)
            print(json.dumps({'done': n, 'total': len(rows), 'id': fid, 'status': status}), flush=True)
    if failures:
        raise SystemExit(f'{len(failures)} flights failed: {failures}')

if __name__ == '__main__':
    main()
