#!/usr/bin/env python3
"""Offline integration of actual metadata ZIP extraction with precharged ranges."""
import json
from pathlib import Path
import tempfile
import zipfile

import actual_builder as a
from durable_coordinator import DurableCoordinator, PrechargedRangeFile, RangePermit

class LocalRanges:
    def __init__(self, data): self.data = data
    def cat_file(self, path, start, end): return self.data[start:end]

def main():
    p = a.load_pipeline()
    rows, _, _ = p.freeze_membership()
    receipt = json.loads((a.FULL / 'metadata_join_receipt.json').read_text())
    selected = next(r for r in rows['train'] if r['id'] in receipt['records'] and
                    (a.FULL / 'metadata/train' / (r['id'] + '.metadata.zip')).is_file())
    eid = selected['id']
    path = a.FULL / 'metadata/train' / (eid + '.metadata.zip')
    source = path.read_bytes()
    if p.sha(path) != receipt['records'][eid]['metadata_zip_sha256']:
        raise RuntimeError('cached metadata hash mismatch')
    with tempfile.TemporaryDirectory(prefix='actual-ranges-', dir='/tmp') as tmp:
        root = Path(tmp)
        (root / '.durable-staging-only').touch()
        coordinator = DurableCoordinator(root, [eid], 0)
        try:
            attempt = coordinator.start_job(eid)
            coordinator.start_server(root / 'budget.sock')
            counted = [0]
            def count(n): counted[0] += n
            rf = PrechargedRangeFile(LocalRanges(source), 'local', len(source), 8_000_000, count,
                                     RangePermit(root / 'budget.sock', eid, attempt))
            out = root / 'metadata.zip'
            p.load_builder().make_metadata_zip(rf, out)
            with zipfile.ZipFile(path) as x, zipfile.ZipFile(out) as y:
                if set(x.namelist()) != set(y.namelist()) or any(x.read(n) != y.read(n) for n in x.namelist()):
                    raise RuntimeError('metadata member mismatch')
            charged = coordinator.state['charged']
            if charged != counted[0] or charged == 0:
                raise RuntimeError('range charge mismatch')
            print(json.dumps({'id': eid, 'metadata_member_parity': True, 'charged_bytes': charged,
                              'network_bytes': 0, 'durable_before_fetch': True}))
        finally:
            coordinator.close()

if __name__ == '__main__': main()
