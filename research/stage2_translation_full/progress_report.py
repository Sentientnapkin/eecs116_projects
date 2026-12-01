#!/usr/bin/env python3
"""One-shot, read-only full-pipeline progress and storage estimate."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
STORAGE = PROJECT / 'research/stage1_20261128'
GATE_DIR = STORAGE / 'storage'
STATUS = HERE / 'data_status.json'
ORCHESTRATION = HERE / 'pipeline_status.json'
MANIFEST = HERE / 'data_manifest.json'
LOG = HERE / 'data.log'
SAMPLES = HERE / 'progress_samples.jsonl'
TOTAL = 9682 + 749


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def recent_completion_count() -> int:
    if not LOG.exists():
        return 0
    count = 0
    with LOG.open(errors='replace') as f:
        for line in f:
            try:
                if json.loads(line).get('event') == 'flight_complete':
                    count += 1
            except Exception:
                pass
    return count


def previous_sample():
    if not SAMPLES.exists():
        return None
    try:
        lines = [x for x in SAMPLES.read_text().splitlines() if x.strip()]
        return json.loads(lines[-1]) if lines else None
    except Exception:
        return None


def save_sample(item):
    old = []
    if SAMPLES.exists():
        try:
            old = [x for x in SAMPLES.read_text().splitlines() if x.strip()][-19:]
        except Exception:
            old = []
    tmp = SAMPLES.with_suffix('.tmp')
    tmp.write_text('\n'.join(old + [json.dumps(item, sort_keys=True)]) + '\n')
    os.replace(tmp, SAMPLES)


def main():
    now = time.time()
    data = read_json(STATUS, {}) or {}
    run = read_json(ORCHESTRATION, {}) or {}
    manifest = read_json(MANIFEST, {}) or {}
    reservations = read_json(GATE_DIR / 'reservations.json', {}) or {}
    infra = read_json(STORAGE / 'infrastructure_status.json', {}) or {}
    usage = shutil.disk_usage('/data')
    counts = data.get('processed', {})
    done = int(counts.get('train', 0)) + int(counts.get('val', 0))
    current = {'observed_epoch_s': now, 'done': done, 'train': int(counts.get('train', 0)),
               'val': int(counts.get('val', 0)), 'status': data.get('status')}
    previous = previous_sample()
    short = None
    if previous:
        dt = now - float(previous.get('observed_epoch_s', now))
        dd = done - int(previous.get('done', done))
        if dt >= 60 and dd >= 0:
            short = {'window_seconds': round(dt, 1), 'flights_per_minute': round(dd * 60 / dt, 2), 'flights': dd}

    elapsed_s = None
    try:
        started = datetime.fromisoformat(str(run['started_utc']).replace('Z', '+00:00')).timestamp()
        elapsed_s = max(1.0, now - started)
    except Exception:
        pass
    lifetime = round(done * 60 / elapsed_s, 2) if elapsed_s else None
    rates = [x for x in (lifetime, short.get('flights_per_minute') if short else None) if x and x > 0]
    eta = None
    if rates and done < TOTAL:
        remaining = TOTAL - done
        eta = {'optimistic_hours': round(remaining / max(rates) / 60, 1),
               'conservative_hours': round(remaining / min(rates) / 60, 1),
               'basis': 'constant observed flight throughput; network stalls/retries can extend this'}

    cap = int(reservations.get('cap_bytes', 600_000_000_000))
    gate_rows = reservations.get('reservations', {})
    reserved = sum(int(v['bytes']) for v in gate_rows.values())
    audit = infra.get('dataset_storage_audit', {})
    occupied = audit.get('known_occupied_bytes') if audit.get('complete') else None
    headroom = 20_000_000_000
    metadata_files = list((HERE / 'metadata').glob('*/*.metadata.zip'))
    shard_files = list((HERE / 'data').glob('*/*.npz'))
    report = {
        'observed_utc': datetime.now(timezone.utc).isoformat(),
        'supervisor_pid': run.get('pid'), 'data_pid': data.get('pid'),
        'supervisor_status': run.get('status'), 'phase': run.get('phase'),
        'data_status': data.get('status'), 'processed': counts,
        'expected': data.get('membership_counts', {'train': 9682, 'val': 749}),
        'completion_fraction': round(done / TOTAL, 5) if TOTAL else None,
        'metadata_only': data.get('metadata_only'), 'test745_opened': data.get('test745_opened'),
        'retryable_failed_ids': data.get('retryable_failed_ids', []),
        'remote_range_bytes': data.get('remote_range_bytes'),
        'range_budget_bytes': 40_000_000_000,
        'recent_log_completed_events': recent_completion_count(),
        'throughput': {'lifetime_flights_per_minute': lifetime, 'recent_sample': short, 'eta': eta},
        'storage': {'filesystem_total_bytes': usage.total, 'filesystem_free_bytes': usage.free,
                    'dataset_cap_bytes': cap, 'dataset_known_occupied_bytes': occupied,
                    'dataset_reserved_bytes': reserved, 'required_headroom_bytes': headroom,
                    'dataset_gate_remaining_after_headroom_bytes': (cap - occupied - reserved - headroom) if occupied is not None else None,
                    'reservation_entries': gate_rows,
                    'current_data_npz_count': len(shard_files), 'current_data_npz_bytes': sum(p.stat().st_size for p in shard_files),
                    'current_metadata_zip_count': len(metadata_files), 'current_metadata_zip_bytes': sum(p.stat().st_size for p in metadata_files)},
        'scene_eval': {'asset_subset_report': str(HERE / 'asset_eval_audit.json'),
                       'final_usable_only_after_full_metadata_and_data_ready': True},
    }
    save_sample(current)
    out = HERE / 'progress_report.json'
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, out)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
