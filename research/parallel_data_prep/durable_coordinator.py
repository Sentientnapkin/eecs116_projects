#!/usr/bin/env python3
"""Opt-in coordinator primitives for future parallel data preparation.

NOT a production entry point. No production directories or networking are
opened by this module. A future orchestrator must own a DurableCoordinator,
serve authorize requests, and exclusively publish all shard and receipt views.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import threading

MAX_REMOTE_BYTES = 40_000_000_000


def write_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.durable-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        dfd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def dump(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':')) + '\n').encode()


def safe_id(value):
    return bool(value) and all(c.isascii() and (c.isalnum() or c in '_-') for c in value)


class DurableCoordinator:
    """Single owner of staged jobs and range budget; atomic replace after each update.

    A whole-file journal is intentionally conservative and makes no claim about
    performance at full dataset scale. It requires the destination filesystem to
    correctly implement flock, atomic replace and durable file/directory fsync.
    """
    def __init__(self, root, job_ids, base_remote, max_remote=MAX_REMOTE_BYTES):
        self.root = Path(root).resolve()
        if not (self.root / '.durable-staging-only').is_file():
            raise ValueError('a dedicated staging marker is required')
        if len(set(job_ids)) != len(job_ids) or not all(safe_id(x) for x in job_ids):
            raise ValueError('IDs must be unique and path-safe')
        if not 0 <= base_remote <= max_remote <= MAX_REMOTE_BYTES:
            raise ValueError('invalid budget')
        self.lock_file = (self.root / '.durable.lock').open('a+')
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.lock_file.close()
            raise
        self.path = self.root / 'coordinator_journal.json'
        self.lock = threading.RLock()
        self.fingerprint = hashlib.sha256(dump(job_ids)).hexdigest()
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
            if (self.state['fingerprint'] != self.fingerprint or self.state['base_remote'] != base_remote
                    or self.state['max_remote'] != max_remote):
                self.lock_file.close()
                raise ValueError('journal identity or budget differs')
        else:
            self.state = {'version': 1, 'fingerprint': self.fingerprint, 'base_remote': base_remote,
                          'max_remote': max_remote, 'charged': 0,
                          'jobs': {j: {'state': 'pending', 'attempt': 0} for j in job_ids}}
            self.persist()
        self.server = None
        self.thread = None

    def persist(self):
        write_atomic(self.path, dump(self.state))

    def start_job(self, eid):
        with self.lock:
            job = self.state['jobs'][eid]
            if job['state'] != 'pending':
                raise RuntimeError('job is already owned or completed')
            job.update(state='inflight', attempt=job['attempt'] + 1, attempt_bytes=0)
            self.persist()
            return job['attempt']

    def authorize(self, eid, attempt, n, per_attempt_cap):
        with self.lock:
            if not isinstance(n, int) or n <= 0 or not isinstance(per_attempt_cap, int) or per_attempt_cap <= 0:
                raise ValueError('invalid range authorization')
            job = self.state['jobs'][eid]
            if job['state'] != 'inflight' or job['attempt'] != attempt:
                raise RuntimeError('stale job or attempt')
            if job['attempt_bytes'] + n > per_attempt_cap:
                raise RuntimeError('per-attempt range cap exceeded')
            if self.state['base_remote'] + self.state['charged'] + n > self.state['max_remote']:
                raise RuntimeError('global range budget exhausted')
            self.state['charged'] += n
            job['attempt_bytes'] += n
            self.persist()  # durable before authorization returns

    def abandon_inflight(self):
        with self.lock:
            for job in self.state['jobs'].values():
                if job['state'] == 'inflight':
                    job['state'] = 'pending'
            self.persist()  # already authorized bytes are never refunded

    def stage(self, eid, data, receipt):
        with self.lock:
            job = self.state['jobs'][eid]
            if job['state'] != 'inflight':
                raise RuntimeError('job is not owned')
            staged = self.root / 'staged' / (eid + '.npz')
            write_atomic(staged, data)
            job.update(state='staged', staged_sha256=hashlib.sha256(data).hexdigest(), receipt=receipt)
            self.persist()

    def commit(self, eid, split):
        with self.lock:
            if split not in ('train', 'val'):
                raise ValueError('invalid split')
            job = self.state['jobs'][eid]
            if job['state'] not in ('staged', 'committed'):
                raise RuntimeError('job is not staged')
            staged = self.root / 'staged' / (eid + '.npz')
            out = self.root / 'data' / split / (eid + '.npz')
            data = staged.read_bytes()
            if hashlib.sha256(data).hexdigest() != job['staged_sha256']:
                raise RuntimeError('staged data corrupt')
            if not out.exists() or hashlib.sha256(out.read_bytes()).hexdigest() != job['staged_sha256']:
                write_atomic(out, data)
            job['state'] = 'committed'
            job['split'] = split
            self.persist()

    def start_server(self, socket_path):
        """Start a local Unix socket broker in coordinator process for workers."""
        path = str(socket_path)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(path)
        server.listen(32)
        server.settimeout(.2)
        self.server = server
        self.socket_path = path
        def serve():
            while self.server is server:
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    try:
                        request = json.loads(conn.makefile('rb').readline(4096))
                        self.authorize(request['id'], request['attempt'], request['bytes'], request['cap'])
                        response = {'ok': True}
                    except Exception as exc:
                        response = {'ok': False, 'error': repr(exc)}
                    try:
                        conn.sendall(dump(response))
                    except OSError:
                        pass  # already journaled, do not refund
        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()

    def close(self):
        if self.server is not None:
            server, self.server = self.server, None
            server.close()
            self.thread.join(timeout=3)
            os.unlink(self.socket_path)
        self.lock_file.close()

    def publish_receipt(self, membership):
        with self.lock:
            records = {eid: dict(job['receipt']) for eid, job in self.state['jobs'].items()
                       if job['state'] == 'committed'}
            receipt = {'status': 'building', 'membership_sha256': membership,
                       'records': records,
                       'remote_range_bytes': self.state['base_remote'] + self.state['charged'],
                       'test745_opened': False}
            write_atomic(self.root / 'metadata_join_receipt.json', dump(receipt))


class RangePermit:
    def __init__(self, socket_path, eid, attempt):
        self.socket_path, self.eid, self.attempt = str(socket_path), eid, attempt

    def __call__(self, count, cap):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(self.socket_path)
            s.sendall(dump({'id': self.eid, 'attempt': self.attempt, 'bytes': count, 'cap': cap}))
            reply = json.loads(s.makefile('rb').readline(4096))
            if not reply['ok']:
                raise RuntimeError(reply['error'])


class PrechargedRangeFile:
    """Seekable ZIP source; reserve requested bytes before invoking cat_file.

    A fresh job attempt is required for every archive retry. An error or short
    response never refunds the precharged amount.
    """
    def __init__(self, fs, path, size, cap, callback, permit):
        self.fs, self.path, self.size, self.pos, self.nread, self.cap, self.callback, self.permit = fs, path, size, 0, 0, cap, callback, permit

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        if self.nread + n > self.cap:
            raise RuntimeError('per-archive cap exceeded')
        self.permit(n, self.cap)
        data = self.fs.cat_file(self.path, start=self.pos, end=self.pos+n)
        self.pos += len(data)
        self.nread += len(data)
        self.callback(len(data))
        return data

    def readable(self): return True
    def seekable(self): return True
