#!/usr/bin/env python3
import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from durable_coordinator import DurableCoordinator, PrechargedRangeFile, RangePermit

class FakeFS:
    def __init__(self, data, fail=False):
        self.data, self.fail, self.calls = data, fail, 0
    def cat_file(self, path, start, end):
        self.calls += 1
        if self.fail:
            raise OSError('simulated failed request')
        return self.data[start:end]


def read_worker(job):
    path, eid, attempt = job
    rf = PrechargedRangeFile(FakeFS(b'0123456789'), 'archive', 10, 10, lambda n: None,
                             RangePermit(path, eid, attempt))
    return rf.read(10)


class DurableTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='durable-tests-', dir='/tmp')
        self.root = Path(self.tmp.name)
        (self.root / '.durable-staging-only').touch()
        self.ids = [f'flight-{i}' for i in range(8)]
        self.coordinator = DurableCoordinator(self.root, self.ids, 10, 100)
    def tearDown(self):
        self.coordinator.close()
        self.tmp.cleanup()
    def test_eight_concurrent_workers_precharge(self):
        socket_path = self.root / 'budget.sock'
        self.coordinator.start_server(socket_path)
        jobs = [(socket_path, eid, self.coordinator.start_job(eid)) for eid in self.ids]
        with concurrent.futures.ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context('spawn')) as pool:
            self.assertEqual(list(pool.map(read_worker, jobs)), [b'0123456789'] * 8)
        self.assertEqual(self.coordinator.state['charged'], 80)
        self.assertEqual(json.loads(self.coordinator.path.read_text())['charged'], 80)
        attempt = self.coordinator.state['jobs'][self.ids[0]]['attempt']
        fs = FakeFS(b'abc')
        rf = PrechargedRangeFile(fs, 'x', 3, 10, lambda n: None, RangePermit(socket_path, self.ids[0], attempt))
        with self.assertRaises(RuntimeError): rf.read(3)
        self.assertEqual(fs.calls, 0)
    def test_failed_request_debited_and_recovery(self):
        socket_path = self.root / 'budget.sock'
        self.coordinator.start_server(socket_path)
        eid = self.ids[0]
        attempt = self.coordinator.start_job(eid)
        fs = FakeFS(b'abcdefghij', fail=True)
        rf = PrechargedRangeFile(fs, 'x', 10, 10, lambda n: None, RangePermit(socket_path, eid, attempt))
        with self.assertRaises(OSError): rf.read(7)
        self.assertEqual(self.coordinator.state['charged'], 7)
        self.coordinator.close()
        self.coordinator = DurableCoordinator(self.root, self.ids, 10, 100)
        self.coordinator.abandon_inflight()
        self.assertEqual(self.coordinator.state['charged'], 7)
        self.assertEqual(self.coordinator.start_job(eid), attempt + 1)
        with self.assertRaises(RuntimeError): self.coordinator.authorize(eid, attempt, 1, 10)
    def test_budget_checked_before_fetch(self):
        n = self.coordinator.start_job(self.ids[1])
        self.coordinator.authorize(self.ids[1], n, 90, 90)
        socket_path = self.root / 'budget.sock'
        self.coordinator.start_server(socket_path)
        attempt = self.coordinator.start_job(self.ids[0])
        fs = FakeFS(b'abc')
        rf = PrechargedRangeFile(fs, 'x', 3, 10, lambda n: None, RangePermit(socket_path, self.ids[0], attempt))
        with self.assertRaises(RuntimeError): rf.read(2)
        self.assertEqual(fs.calls, 0)
        self.assertEqual(self.coordinator.state['charged'], 90)
    def test_restart_staged_publication_and_receipts(self):
        eid = self.ids[0]
        self.coordinator.start_job(eid)
        receipt = {'id': eid, 'split': 'train', 'shard_path': f'data/train/{eid}.npz', 'examples': 12}
        self.coordinator.stage(eid, b'fixture bytes', receipt)
        self.coordinator.close()
        self.coordinator = DurableCoordinator(self.root, self.ids, 10, 100)
        self.coordinator.commit(eid, 'train')
        self.coordinator.publish_receipt({'all': 'frozen'})
        self.assertEqual((self.root / receipt['shard_path']).read_bytes(), b'fixture bytes')
        result = json.loads((self.root / 'metadata_join_receipt.json').read_text())
        self.assertEqual(result['records'][eid], receipt)
        self.assertEqual(result['remote_range_bytes'], 10)
        self.coordinator.commit(eid, 'train')
        self.coordinator.publish_receipt({'all': 'frozen'})
        self.assertEqual(json.loads((self.root / 'metadata_join_receipt.json').read_text()), result)
    def test_abrupt_crashes_across_publication(self):
        script = """import os, sys
from durable_coordinator import DurableCoordinator
root, point = sys.argv[1:]
c = DurableCoordinator(root, ['flight'], 10, 100)
c.start_job('flight')
c.authorize('flight', 1, 7, 10)
rec = {'id': 'flight', 'split': 'train', 'shard_path': 'data/train/flight.npz'}
c.stage('flight', b'abc', rec)
if point == 'stage': os._exit(91)
c.commit('flight', 'train')
if point == 'commit': os._exit(91)
c.publish_receipt({'all': 'frozen'})
os._exit(91)
"""
        for point in ('stage', 'commit', 'receipt'):
            with self.subTest(point=point), tempfile.TemporaryDirectory(dir='/tmp') as tmp:
                root = Path(tmp)
                (root / '.durable-staging-only').touch()
                env = dict(os.environ, PYTHONPATH=str(Path(__file__).parent))
                proc = subprocess.run([sys.executable, '-c', script, tmp, point], env=env)
                self.assertEqual(proc.returncode, 91)
                coordinator = DurableCoordinator(root, ['flight'], 10, 100)
                try:
                    coordinator.commit('flight', 'train')
                    coordinator.publish_receipt({'all': 'frozen'})
                    receipt = json.loads((root / 'metadata_join_receipt.json').read_text())
                    self.assertEqual(receipt['remote_range_bytes'], 17)
                    self.assertEqual((root / 'data/train/flight.npz').read_bytes(), b'abc')
                    self.assertEqual(list(receipt['records']), ['flight'])
                finally:
                    coordinator.close()

    def test_unique_owner_and_frozen_identity(self):
        self.coordinator.start_job(self.ids[0])
        with self.assertRaises(RuntimeError): self.coordinator.start_job(self.ids[0])
        with self.assertRaises(BlockingIOError): DurableCoordinator(self.root, self.ids, 10, 100)
        self.coordinator.close()
        with self.assertRaises(ValueError): DurableCoordinator(self.root, list(reversed(self.ids)), 10, 100)
        self.coordinator = DurableCoordinator(self.root, self.ids, 10, 100)

if __name__ == '__main__': unittest.main()
