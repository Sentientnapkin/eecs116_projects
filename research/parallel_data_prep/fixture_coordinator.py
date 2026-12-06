#!/usr/bin/env python3
"""Fixture-only crash-recoverable parallel publication prototype. Never use for production.

Fixture spec: {"membership_sha256": {...}, "flights": [{"id", "split",
"source", "range_bytes", "receipt"}]}. Sources are small local NPZs.
The SQLite journal is authoritative; JSON and shard files are derived views.
"""
import argparse
import concurrent.futures
import ctypes
import multiprocessing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import tempfile

MARKER = '.fixture-coordinator-only'
MAX_FIXTURE_SIZE = 8_000_000
MAX_RANGE = 40_000_000_000
STOP = False


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.fixture-tmp-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        d = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(d)
        finally:
            os.close(d)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + '\n').encode()


def fixture_work(row):
    # No network access, shared writes, or production imports in worker processes.
    source = Path(row['source'])
    if source.stat().st_size > MAX_FIXTURE_SIZE:
        raise ValueError('fixture too large')
    return source.read_bytes()


def worker_init(parent_pid):
    # Workers must not retain the coordinator lock or survive a coordinator crash.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM) != 0:  # Linux PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
    if os.getppid() != parent_pid:  # parent may have died before prctl
        os._exit(92)


def stop_handler(_sig, _frame):
    global STOP
    STOP = True


def crash(point, selected):
    if point == selected:
        os._exit(91)


def sync_views(db, root, membership, crash_at=None):
    rows = list(db.execute('SELECT id, split, data, receipt FROM jobs WHERE state IN (\'staged\',\'committed\') ORDER BY ordinal'))
    records = {}
    for eid, split, data, receipt_text in rows:
        rec = json.loads(receipt_text)
        out = root / 'data' / split / (eid + '.npz')
        if not out.is_file() or digest(out.read_bytes()) != rec['shard_sha256']:
            atomic_write(out, data)
        records[eid] = rec
    crash('after_shard', crash_at)
    budget = db.execute('SELECT value FROM meta WHERE key=\'range_bytes\'').fetchone()[0]
    receipt = {'status': 'building', 'membership_sha256': membership, 'records': records,
               'remote_range_bytes': int(budget), 'test745_opened': False}
    atomic_write(root / 'metadata_join_receipt.json', json_bytes(receipt))
    crash('after_receipt', crash_at)
    with db:
        db.execute("UPDATE jobs SET state='committed' WHERE state='staged'")
    counts = dict(db.execute("SELECT split, count(*) FROM jobs WHERE state='committed' GROUP BY split"))
    pending = db.execute("SELECT count(*) FROM jobs WHERE state!='committed'").fetchone()[0]
    status = {'status': 'building' if pending else 'data_ready', 'processed': {s: counts.get(s, 0) for s in ('train', 'val')},
              'remote_range_bytes': int(budget), 'test745_opened': False}
    atomic_write(root / 'data_status.json', json_bytes(status))


def run(spec_path, root, workers, budget, crash_at):
    global STOP
    root = root.resolve()
    if not (root / MARKER).is_file():
        raise ValueError('destination must have fixture-only marker; never point at production')
    spec = json.loads(spec_path.read_text())
    flights = spec['flights']
    ids = set()
    for row in flights:
        eid, split = row['id'], row['split']
        if not eid or not all(c.isalnum() or c in '-_' for c in eid) or split not in ('train', 'val') or eid in ids:
            raise ValueError('invalid or duplicate fixture ID')
        ids.add(eid)
        if not 0 <= int(row['range_bytes']) <= MAX_RANGE:
            raise ValueError('invalid fixture range charge')
    if not 0 <= budget <= MAX_RANGE:
        raise ValueError('invalid range limit')
    fingerprint = digest(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode())
    with (root / '.coordinator.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = sqlite3.connect(root / 'fixture_journal.sqlite3')
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=FULL')
        db.executescript('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);'
                         'CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, split TEXT, ordinal INTEGER UNIQUE, '
                         'state TEXT, data BLOB, receipt TEXT);')
        with db:
            db.execute("INSERT OR IGNORE INTO meta VALUES ('fingerprint', ?)", (fingerprint,))
            db.execute("INSERT OR IGNORE INTO meta VALUES ('range_bytes', '0')")
            if db.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()[0] != fingerprint:
                raise ValueError('fixture membership/spec changed across restart')
            for n, row in enumerate(flights):
                db.execute("INSERT OR IGNORE INTO jobs (id,split,ordinal,state) VALUES (?,?,?,'pending')", (row['id'],row['split'],n))
            # In-flight charges are intentionally retained: a killed worker may have consumed all of its allowance.
            db.execute("UPDATE jobs SET state='pending' WHERE state='inflight'")
        for tmp in root.rglob('.fixture-tmp-*'):
            if tmp.is_file():
                tmp.unlink()
        sync_views(db, root, spec['membership_sha256'])
        signal.signal(signal.SIGTERM, stop_handler)
        signal.signal(signal.SIGINT, stop_handler)
        by_id = {r['id']: r for r in flights}
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                                    initializer=worker_init, initargs=(os.getpid(),)) as pool:
            while not STOP:
                pending = [r[0] for r in db.execute("SELECT id FROM jobs WHERE state='pending' ORDER BY ordinal LIMIT ?", (workers,))]
                if not pending:
                    break
                submitted = []
                for eid in pending:
                    row = by_id[eid]
                    amount = int(row['range_bytes'])
                    with db:
                        used = int(db.execute("SELECT value FROM meta WHERE key='range_bytes'").fetchone()[0])
                        if used + amount > budget:
                            raise RuntimeError('fixture range budget exhausted')
                        db.execute("UPDATE meta SET value=? WHERE key='range_bytes'", (str(used + amount),))
                        db.execute("UPDATE jobs SET state='inflight' WHERE id=?", (eid,))
                    submitted.append((row, pool.submit(fixture_work, row)))
                for row, future in submitted:
                    data = future.result()
                    rec = dict(row['receipt'])
                    rec.update(id=row['id'], split=row['split'], shard_path=f"data/{row['split']}/{row['id']}.npz", shard_sha256=digest(data))
                    with db:
                        db.execute("UPDATE jobs SET state='staged',data=?,receipt=? WHERE id=? AND state='inflight'", (data, json.dumps(rec, sort_keys=True), row['id']))
                    crash('after_journal', crash_at)
                    sync_views(db, root, spec['membership_sha256'], crash_at)
        sync_views(db, root, spec['membership_sha256'])
        db.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture-spec', required=True, type=Path)
    p.add_argument('--fixture-output', required=True, type=Path)
    p.add_argument('--workers', type=int, choices=(1, 4), default=4)
    p.add_argument('--budget', type=int, default=MAX_RANGE)
    p.add_argument('--crash-at', choices=('after_journal', 'after_shard', 'after_receipt'))
    args = p.parse_args()
    run(args.fixture_spec, args.fixture_output, args.workers, args.budget, args.crash_at)


if __name__ == '__main__':
    main()
