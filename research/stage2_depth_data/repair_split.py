#!/usr/bin/env python3
"""Select cache-backed VAL flights by canonical episode asset identity."""
import hashlib, json, sys, zipfile
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian'); PROJECT=ROOT/'eecs116_projects'
HERE=Path(__file__).resolve().parent; GEN3=ROOT/'gen3'; CACHE=GEN3/'agents/net/cache'; KEEP=GEN3/'out/keep'
sys.path.insert(0,str(PROJECT/'research/round4_20261127/rotation_learning'))
from r4_rotation_labels import make_metadata_zip
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
sys.path.insert(0,str(HERE))
from audit_scene_membership import asset, sha

def protected_ids():
    b=GEN3/'research/round4_20261127/strong'; out=set()
    for n in ('screen_manifest.json','confirm_manifest.json'):
        out.update(x['id'] for x in json.loads((b/n).read_text()))
    return out

def main():
    old_path=HERE/'manifest.json'; v1_path=HERE/'manifest_v1_flight_only.json'
    if not v1_path.exists(): v1_path.write_bytes(old_path.read_bytes())
    old=json.loads(v1_path.read_text())
    audit=json.loads((HERE/'scene_membership_audit.json').read_text())
    train_assets={r['episode_asset'] for r in audit['records'] if r['split']=='train'}
    if len(train_assets)!=32: raise RuntimeError('expected 32 audited TRAIN assets')
    blocked=protected_ids(); candidates=[]; skipped=[]
    zips={p.stem:p for p in KEEP.glob('s3v3va-*.zip')}
    ids=sorted(p.stem for p in (CACHE/'val').glob('s3v3va-*.npz')
               if p.stem in zips and p.stem not in blocked)
    for eid in ids:
        src=zips[eid]; tmp=HERE/f'.select-{eid}.metadata.zip'
        try:
            size=src.stat().st_size
            meta_bytes=make_metadata_zip(src,tmp); ep=read_episode(tmp,frames='none')
            ident=asset(ep)
            cls={'fo':'forest','ro':'room','wa':'warehouse'}[eid.split('-')[1]]
            if ident['asset_key'] in train_assets:
                skipped.append({'id':eid,'reason':'TRAIN_ASSET_OVERLAP','asset_key':ident['asset_key']})
            else:
                candidates.append({'id':eid,'split':'val','setting_class':cls,'source_zip':str(src),
                    'source_zip_bytes':size,'metadata_uncompressed_bytes':meta_bytes,
                    'asset_key':ident['asset_key'],'asset_basis':ident['asset_basis'],
                    'asset_source':ident['asset_source'],'roster_scene':None,
                    'cached_rgb':str(CACHE/'val'/f'{eid}.npz'),
                    'cached_rgb_sha256':sha(CACHE/'val'/f'{eid}.npz')})
        except Exception as e:
            skipped.append({'id':eid,'reason':'METADATA_JOIN_FAILED','error':repr(e)})
        finally: tmp.unlink(missing_ok=True)

    # One deterministic representative per canonical asset. Prefer class
    # balance 3 forest / 3 room / 2 warehouse; fill any shortfall from the
    # remaining class pools in round-robin order to maximize unique coverage.
    perclass={c:{} for c in ('forest','room','warehouse')}
    for r in candidates:
        perclass[r['setting_class']].setdefault(r['asset_key'],r)
    quotas={'forest':3,'room':3,'warehouse':2}; chosen=[]; used=set()
    for cls in ('forest','room','warehouse'):
        for key,r in sorted(perclass[cls].items(),key=lambda kv:kv[1]['id']):
            if sum(x['setting_class']==cls for x in chosen)>=quotas[cls]: break
            if key not in used: chosen.append(r);used.add(key)
    while len(chosen)<8:
        changed=False
        for cls in ('forest','room','warehouse'):
            if len(chosen)>=8:break
            for key,r in sorted(perclass[cls].items(),key=lambda kv:kv[1]['id']):
                if key not in used:
                    chosen.append(r);used.add(key);changed=True;break
        if not changed:break
    train_asset_records={r['id']:r for r in audit['records'] if r['split']=='train'}
    train_membership=[]
    for r in old['train_membership']:
        ar=train_asset_records[r['id']]
        train_membership.append({**r,'asset_key':ar['episode_asset'],'asset_basis':ar['asset_basis'],
                                 'asset_source':ar['asset_source']})
    train_keys=[r['episode_asset'] for r in audit['records'] if r['split']=='train']
    manifest={'version':2,'selection_basis':'canonical episode asset key; disjoint from all audited TRAIN assets',
        'train_membership':train_membership,'val_membership':chosen,
        'protected_ids_excluded':len(blocked),'unique_train_assets':len(train_assets),
        'unique_val_assets':len({r['asset_key'] for r in chosen}),
        'train_val_asset_overlap':sorted(set(train_keys)&{r['asset_key'] for r in chosen}),
        'candidate_val_cache_count':len(ids),'candidate_val_metadata_joined':len(candidates)+len(skipped),
        'eligible_val_asset_count':len({r['asset_key'] for r in candidates}),
        'class_counts':{c:sum(r['setting_class']==c for r in chosen) for c in ('forest','room','warehouse')},
        'requested_val_count':8,'selected_val_count':len(chosen),'skipped_summary':
            {'train_asset_overlap':sum(r.get('reason')=='TRAIN_ASSET_OVERLAP' for r in skipped),
             'metadata_join_failed':sum(r.get('reason')=='METADATA_JOIN_FAILED' for r in skipped)},
        'test745_opened':False}
    manifest['val_asset_disjoint']=(len(chosen)==len({r['asset_key'] for r in chosen}) and not manifest['train_val_asset_overlap'])
    if not manifest['val_asset_disjoint']: raise RuntimeError('asset disjointness invariant failed')
    # Preserve a detailed candidate receipt separately so the compact manifest
    # remains useful as a launch input.
    detail={'manifest':manifest,'train_asset_keys':sorted(train_assets),
        'eligible_val_candidates':candidates,'excluded_candidates':skipped}
    for path,obj in ((HERE/'manifest_v2.json',manifest),(HERE/'split_repair_audit.json',detail)):
        t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n');t.replace(path)
    print(json.dumps({'status':'complete','candidate_cache_flights':len(ids),
        'eligible_distinct_val_assets':manifest['eligible_val_asset_count'],
        'selected_val':[(r['id'],r['setting_class'],r['asset_key']) for r in chosen],
        'class_counts':manifest['class_counts'],'val_asset_disjoint':manifest['val_asset_disjoint']},indent=2))
if __name__=='__main__': main()
