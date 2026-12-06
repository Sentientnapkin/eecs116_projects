#!/usr/bin/env python3
"""Offline real cached replay and isolated publication/resume integration check."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import actual_builder as a


def main():
    p = a.load_pipeline()
    pipeline_hash = p.sha(a.PIPELINE)
    records, _, hashes = p.freeze_membership()
    receipt = json.loads((a.FULL / 'metadata_join_receipt.json').read_text())
    if receipt['membership_sha256'] != hashes:
        raise RuntimeError('membership mismatch')
    jobs = []
    for row in records['train']:
        eid = row['id']
        rec = receipt['records'].get(eid)
        if rec and rec.get('data_pipeline_sha256') == pipeline_hash and (a.FULL / 'metadata/train' / f'{eid}.metadata.zip').is_file() and (a.FULL / rec['shard_path']).is_file():
            jobs.append((row, rec, pipeline_hash))
        if len(jobs) == 4:
            break
    if len(jobs) != 4:
        raise RuntimeError('need four cached examples')
    flights = []
    for job in jobs:
        row, rec, _ = job
        parity = a.compare(job)
        if not all(parity[k] for k in ('byte_identical', 'semantic_parity', 'dropped_parity')):
            raise RuntimeError('production replay parity failure')
        flights.append({'id': row['id'], 'split': row['split'], 'source': str(a.FULL / rec['shard_path']),
                        'range_bytes': 0, 'receipt': rec})
    with tempfile.TemporaryDirectory(prefix='actual-replay-', dir='/tmp') as tmp:
        root = Path(tmp)
        spec = root / 'spec.json'
        spec.write_text(json.dumps({'membership_sha256': hashes, 'flights': flights}))
        views = []
        for workers in (1, 4):
            output = root / f'out-{workers}'
            output.mkdir()
            (output / '.fixture-coordinator-only').touch()
            cmd = [sys.executable, str(Path(__file__).with_name('fixture_coordinator.py')), '--fixture-spec', str(spec),
                   '--fixture-output', str(output), '--workers', str(workers)]
            crash = subprocess.run(cmd + ['--crash-at', 'after_shard'], capture_output=True, text=True)
            if crash.returncode != 91:
                raise RuntimeError(f'crash injection failed: {crash.stderr}')
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            before = (output / 'metadata_join_receipt.json').read_bytes()
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            if (output / 'metadata_join_receipt.json').read_bytes() != before:
                raise RuntimeError('resume changed receipt')
            view = json.loads(before)
            for row in flights:
                rec = view['records'][row['id']]
                if rec != row['receipt'] or (output / rec['shard_path']).read_bytes() != Path(row['source']).read_bytes():
                    raise RuntimeError('receipt or shard differs from production')
            views.append(view)
        if views[0] != views[1]:
            raise RuntimeError('one/four worker output differs')
        print(json.dumps({'flights': [j[0]['id'] for j in jobs], 'byte_identical': 4, 'workers': [1, 4],
                          'crash_after_shard_recovered': True, 'idempotent_resume': True,
                          'production_receipts_preserved': True, 'remote_bytes': 0}, indent=2))


if __name__ == '__main__':
    main()
