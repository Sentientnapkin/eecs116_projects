#!/usr/bin/env python3
"""Derive provisional/final asset-disjoint validation IDs from cached episode metadata.

This reads only the metadata-only ZIPs already materialized by data_pipeline.py.
It never reads RGB members, touches TEST745, or fetches data from the network.
The canonical identity function is imported from stage2_depth_data.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DEFAULT_META = HERE / 'metadata'
DEFAULT_MANIFEST = HERE / 'data_manifest.json'
DEFAULT_RECEIPT = HERE / 'metadata_join_receipt.json'
DEFAULT_STATUS = HERE / 'data_status.json'
DEFAULT_OUTPUT = HERE / 'asset_eval_audit.json'
CANONICAL_HELPER = PROJECT / 'research/stage2_depth_data/audit_scene_membership.py'


def load_asset_helper():
    spec = importlib.util.spec_from_file_location('stage2_depth_asset_key_helper', CANONICAL_HELPER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot load canonical asset helper: {CANONICAL_HELPER}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_episode_metadata(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path, 'r') as archive:
        matches = [n for n in archive.namelist() if n.endswith('/episode.json') and n.count('/') == 1]
        if len(matches) != 1:
            raise RuntimeError(f'{path}: expected one episode.json member, found {len(matches)}')
        value = json.loads(archive.read(matches[0]))
    if not isinstance(value.get('meta'), dict):
        raise RuntimeError(f'{path}: missing episode meta object')
    return value


def metadata_path(root: Path, split: str, eid: str) -> Path:
    return root / split / f'{eid}.metadata.zip'


def audit(meta_root: Path = DEFAULT_META, manifest_path: Path = DEFAULT_MANIFEST,
          receipt_path: Path = DEFAULT_RECEIPT, status_path: Path = DEFAULT_STATUS,
          output_path: Path = DEFAULT_OUTPUT, allow_partial: bool = False) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    expected = {'train': list(manifest['train_ids']), 'val': list(manifest['val_ids'])}
    if len(expected['train']) != 9682 or len(expected['val']) != 749:
        raise RuntimeError('frozen membership must contain exactly 9,682 train and 749 val IDs')
    if set(expected['train']) & set(expected['val']):
        raise RuntimeError('frozen train/validation membership overlap')
    if any(not (x.startswith('s3tr-') or x.startswith('s3v3tr-')) for x in expected['train']):
        raise RuntimeError('unexpected ID in training membership')
    if any(not x.startswith('s3v3va-') for x in expected['val']):
        raise RuntimeError('unexpected ID in validation membership')

    helper = load_asset_helper()
    known: dict[str, dict[str, dict[str, Any]]] = {'train': {}, 'val': {}}
    missing: dict[str, list[str]] = {'train': [], 'val': []}
    problems: list[dict[str, str]] = []
    # Asset helper may hash an on-disk GLB or conta file. Cache by the source key
    # so repeated scene assets are hashed once, with bounded memory use.
    key_cache: dict[str, dict[str, str]] = {}
    records = receipt.get('records', {})
    for split in ('train', 'val'):
        for eid in expected[split]:
            p = metadata_path(meta_root, split, eid)
            if not p.is_file():
                missing[split].append(eid)
                continue
            try:
                ep = read_episode_metadata(p)
                flight = ep['meta'].get('flight', {})
                observed_id = flight.get('id') or ep.get('name') or ep.get('config', {}).get('episode', {}).get('name')
                if observed_id != eid:
                    raise RuntimeError(f'episode metadata ID mismatch: {observed_id!r}')
                observed_split = flight.get('split')
                if observed_split and observed_split != split:
                    raise RuntimeError(f'episode metadata split mismatch: {observed_split!r}')
                raw = flight.get('glb') or ep['meta'].get('spawn', {}).get('scene')
                if not raw:
                    raise RuntimeError('no glb or spawn.scene identity')
                raw = str(raw)
                if raw not in key_cache:
                    key_cache[raw] = helper.asset(SimpleNamespace(meta=ep['meta'], name=eid))
                identity = dict(key_cache[raw])
                # A receipt hash binds this read to the pipeline-produced metadata
                # cache where present; skip/flag any cache mutation.
                expected_zip_hash = records.get(eid, {}).get('metadata_zip_sha256')
                if expected_zip_hash and helper.sha(p) != expected_zip_hash:
                    raise RuntimeError('metadata ZIP hash differs from pipeline receipt')
                known[split][eid] = {
                    'asset_key': identity['asset_key'],
                    'asset_basis': identity['asset_basis'],
                    'asset_source': identity['asset_source'],
                    'roster_scene_display': flight.get('scene'),
                }
            except Exception as exc:
                problems.append({'id': eid, 'split': split, 'error': repr(exc)})

    train_assets = {r['asset_key'] for r in known['train'].values()}
    val_assets = {r['asset_key'] for r in known['val'].values()}
    overlaps = sorted(train_assets & val_assets)
    known_train_complete = len(known['train']) == len(expected['train']) and not problems
    known_val_complete = len(known['val']) == len(expected['val']) and not problems
    data_ready = status.get('status') in ('data_ready', 'data_complete', 'complete')
    final = data_ready and known_train_complete and known_val_complete
    if not allow_partial and not final:
        raise RuntimeError('full metadata/data_ready gate not satisfied; rerun with --partial for provisional audit')

    # In partial mode these IDs are provisional; future unseen training assets can
    # disqualify them. The final list is usable only if the complete data gate passed.
    provisional_candidates = sorted(eid for eid, rec in known['val'].items()
                                     if rec['asset_key'] not in train_assets)
    final_candidates = provisional_candidates if final else []
    result = {
        'schema': 'translation_asset_disjoint_validation.v1',
        'status': 'complete' if final else 'partial_metadata_audit',
        'data_status': status.get('status'),
        'membership_counts': {'train': len(expected['train']), 'val': len(expected['val'])},
        'metadata_available_counts': {'train': len(known['train']), 'val': len(known['val'])},
        'metadata_missing_counts': {s: len(missing[s]) for s in missing},
        'metadata_missing_ids': missing,
        'identity_errors': problems,
        'canonical_asset_helper': str(CANONICAL_HELPER),
        'asset_identity_rule': 'stage2_depth_data.audit_scene_membership.asset; local GLB/conta content SHA when available, opaque conta ID or normalized path otherwise; roster labels are display only',
        'train_unique_known_asset_count': len(train_assets),
        'val_unique_known_asset_count': len(val_assets),
        'known_train_val_asset_overlap_count': len(overlaps),
        'known_train_val_asset_overlap': overlaps,
        'asset_disjoint_validation_ids': final_candidates,
        'provisional_asset_disjoint_validation_ids': provisional_candidates,
        'final_subset_usable': final,
        'interpretation': ('Final asset-disjoint subset computed against all frozen train IDs.' if final else
                           'Provisional only: any candidate can be removed when additional train metadata arrives; no held-out-scene or final-benchmark claim.'),
        'test745_opened': False,
        'rgb_members_read': False,
        'network_access': False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + '.tmp')
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    tmp.replace(output_path)
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial', action='store_true', help='write provisional findings before all metadata is ready')
    p.add_argument('--metadata-dir', type=Path, default=DEFAULT_META)
    p.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    p.add_argument('--receipt', type=Path, default=DEFAULT_RECEIPT)
    p.add_argument('--status', type=Path, default=DEFAULT_STATUS)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    a = p.parse_args()
    try:
        result = audit(a.metadata_dir, a.manifest, a.receipt, a.status, a.output, a.partial)
        print(json.dumps({k: result[k] for k in ('status', 'metadata_available_counts',
              'known_train_val_asset_overlap_count', 'asset_disjoint_validation_ids',
              'provisional_asset_disjoint_validation_ids', 'final_subset_usable')}, indent=2))
        return 0
    except Exception as e:
        print(f'asset audit failed: {e!r}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
