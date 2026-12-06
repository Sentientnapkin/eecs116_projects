#!/usr/bin/env python3
"""Offline integration tests: subprocess crashes, replay, ownership and budget."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SCRIPT = Path(__file__).with_name('fixture_coordinator.py')


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='coordinator-fixture-', dir='/tmp')
        self.root = Path(self.temp.name)
        self.out = self.root / 'out'
        self.out.mkdir()
        (self.out / '.fixture-coordinator-only').touch()
        rows = []
        for n in range(8):
            source = self.root / f'input-{n}.npz'
            np.savez_compressed(source, images0=np.arange(12, dtype=np.uint8).reshape(1, 3, 4), index=np.array([n]))
            rows.append({'id': f'fixture-{n}', 'split': 'train' if n < 6 else 'val', 'source': str(source),
                         'range_bytes': 10, 'receipt': {'examples': 1, 'source_kind': 'fixture', 'cache_sha256': f'cache-{n}'}})
        self.spec = {'membership_sha256': {'all': 'fixture-hash'}, 'flights': rows}
        self.spec_path = self.root / 'spec.json'
        self.spec_path.write_text(json.dumps(self.spec))

    def tearDown(self):
        self.temp.cleanup()

    def run_coordinator(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), '--fixture-spec', str(self.spec_path),
                               '--fixture-output', str(self.out), *args], capture_output=True, text=True)

    def assert_complete(self):
        receipt = json.loads((self.out / 'metadata_join_receipt.json').read_text())
        self.assertEqual(set(receipt['records']), {r['id'] for r in self.spec['flights']})
        self.assertEqual(receipt['membership_sha256'], self.spec['membership_sha256'])
        self.assertFalse(receipt['test745_opened'])
        for row in self.spec['flights']:
            rec = receipt['records'][row['id']]
            self.assertEqual(rec['examples'], 1)
            self.assertEqual((self.out / rec['shard_path']).read_bytes(), Path(row['source']).read_bytes())
        status = json.loads((self.out / 'data_status.json').read_text())
        self.assertEqual(status['processed'], {'train': 6, 'val': 2})
        self.assertEqual(status['status'], 'data_ready')
        return receipt

    def test_parallel_parity_and_idempotent_resume(self):
        p = self.run_coordinator('--workers', '4')
        self.assertEqual(p.returncode, 0, p.stderr)
        first = self.assert_complete()
        self.assertEqual(first['remote_range_bytes'], 80)
        p = self.run_coordinator('--workers', '1')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.assert_complete(), first)

    def test_one_and_four_workers_produce_same_receipts(self):
        self.assertEqual(self.run_coordinator('--workers', '4').returncode, 0)
        parallel = self.assert_complete()
        first_out = self.out
        self.out = self.root / 'serial'
        self.out.mkdir()
        (self.out / '.fixture-coordinator-only').touch()
        p = self.run_coordinator('--workers', '1')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.assert_complete(), parallel)
        self.out = first_out

    def test_single_coordinator_ownership(self):
        import fcntl
        with (self.out / '.coordinator.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertNotEqual(self.run_coordinator().returncode, 0)
        self.assertEqual(self.run_coordinator().returncode, 0)

    def test_crash_recovery_at_each_publication_boundary(self):
        for point in ('after_journal', 'after_shard', 'after_receipt'):
            with self.subTest(point=point):
                for path in self.out.iterdir():
                    if path.name != '.fixture-coordinator-only':
                        if path.is_dir():
                            import shutil
                            shutil.rmtree(path)
                        else:
                            path.unlink()
                p = self.run_coordinator('--crash-at', point)
                self.assertEqual(p.returncode, 91, p.stderr)
                (self.out / '.fixture-tmp-orphan').write_text('partial')
                p = self.run_coordinator('--workers', '4')
                self.assertEqual(p.returncode, 0, p.stderr)
                receipt = self.assert_complete()
                self.assertGreaterEqual(receipt['remote_range_bytes'], 80)
                self.assertLessEqual(receipt['remote_range_bytes'], 110)
                self.assertFalse((self.out / '.fixture-tmp-orphan').exists())
                with sqlite3.connect(self.out / 'fixture_journal.sqlite3') as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM jobs WHERE state='committed'").fetchone()[0], 8)

    def test_budget_is_conservative_and_durable(self):
        p = self.run_coordinator('--budget', '35')
        self.assertNotEqual(p.returncode, 0)
        with sqlite3.connect(self.out / 'fixture_journal.sqlite3') as db:
            used = int(db.execute("SELECT value FROM meta WHERE key='range_bytes'").fetchone()[0])
        self.assertEqual(used, 30)
        p = self.run_coordinator('--budget', '110')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.assert_complete()['remote_range_bytes'], 110)

    def test_duplicate_members_and_missing_marker_rejected(self):
        self.spec['flights'].append(self.spec['flights'][0])
        self.spec_path.write_text(json.dumps(self.spec))
        self.assertNotEqual(self.run_coordinator().returncode, 0)
        (self.out / '.fixture-coordinator-only').unlink()
        self.assertNotEqual(self.run_coordinator().returncode, 0)

    def test_fixture_spec_change_rejected(self):
        self.assertEqual(self.run_coordinator().returncode, 0)
        self.spec['membership_sha256']['all'] = 'changed'
        self.spec_path.write_text(json.dumps(self.spec))
        self.assertNotEqual(self.run_coordinator().returncode, 0)


if __name__ == '__main__':
    unittest.main()
