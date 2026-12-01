#!/usr/bin/env python3
"""Freeze a deterministic, balanced flight-level 96/24 translation pilot manifest."""
import hashlib, json
from pathlib import Path

ROOT=Path('/data/backups/rganapa/Sebastian')
GEN3=ROOT/'gen3'
CACHE=GEN3/'agents/net/cache'
OUT=Path(__file__).resolve().parent
SEED='stage2-relative-translation-pilot-v1'
CLASSES=('forest','room','warehouse')

def protected_ids():
    p=GEN3/'research/round4_20261127/strong'
    ids=set()
    for n in ('screen_manifest.json','confirm_manifest.json'):
        ids.update(r['id'] for r in json.loads((p/n).read_text()))
    return ids

def rank(eid): return hashlib.sha256((SEED+'|'+eid).encode()).hexdigest()
def main():
    protected=protected_ids()
    tids={p.stem for p in (CACHE/'train').glob('*.npz')}
    vids={p.stem for p in (CACHE/'val').glob('*.npz')}
    train_meta={}
    for line in (CACHE/'train_meta.jsonl').open():
        r=json.loads(line)
        if r.get('id'): train_meta[r['id']]=r
    selected_train=[]
    for c in CLASSES:
        candidates=[r for eid,r in train_meta.items() if eid in tids and eid not in protected and
                    r.get('quality')=='ok' and str(r.get('roster_version'))=='3' and
                    r.get('split')=='train' and r.get('setting_class')==c]
        # Prioritize distinct scene/variant strata, then deterministically fill remaining slots.
        candidates.sort(key=lambda r:(rank(r['id']),r['id']))
        chosen=[]; seen=set()
        for r in candidates:
            env=(str(r.get('scene','')),str(r.get('scene_variant','')))
            if env not in seen:
                chosen.append(r); seen.add(env)
            if len(chosen)==32: break
        if len(chosen)<32:
            chosen_ids={r['id'] for r in chosen}
            chosen += [r for r in candidates if r['id'] not in chosen_ids][:32-len(chosen)]
        if len(chosen)!=32: raise RuntimeError(f'{c}: only {len(chosen)} train candidates')
        selected_train.extend(chosen)
    keep=GEN3/'out/keep'
    val_candidates=[]
    for p in keep.glob('s3v3va-*.zip'):
        eid=p.stem; code=eid.split('-')[1] if len(eid.split('-'))>2 else ''
        c={'fo':'forest','ro':'room','wa':'warehouse'}.get(code)
        if c and eid in vids and eid not in protected:
            val_candidates.append({'id':eid,'split':'val','setting_class':c,'local_zip':str(p),
                'cache_path':str(CACHE/'val'/f'{eid}.npz')})
    selected_val=[]
    for c in CLASSES:
        arr=[r for r in val_candidates if r['setting_class']==c]
        arr.sort(key=lambda r:(rank(r['id']),r['id']))
        if len(arr)<8: raise RuntimeError(f'{c}: only {len(arr)} local cached val archives')
        selected_val.extend(arr[:8])
    # Attach the source roster metadata to each train row; IDs and class are independently checked later.
    for r in selected_train:
        r['split']='train'; r['cache_path']=str(CACHE/'train'/f"{r['id']}.npz")
    tidsel={r['id'] for r in selected_train}; vidsel={r['id'] for r in selected_val}
    if tidsel & vidsel: raise RuntimeError('flight overlap across split')
    if (tidsel|vidsel)&protected: raise RuntimeError('frozen screen/confirmation contamination')
    manifest={
      'status':'frozen_before_training','seed':SEED,'policy':'32 train and 8 val flights per class; deterministic SHA256 order; scene/scene_variant diversity prioritized in train selection',
      'train':selected_train,'val':selected_val,
      'cache_membership_counts':{'train':len(tids),'val':len(vids)},
      'val_local_metadata_availability':len(list(keep.glob('s3v3va-*.zip'))),
      'selected_counts_by_class':{c:{'train':sum(r['setting_class']==c for r in selected_train),'val':sum(r['setting_class']==c for r in selected_val)} for c in CLASSES},
      'train_val_flight_overlap_count':0,'frozen_screen_confirmation_ids_excluded':True,'test745_opened':False,
      'scene_overlap_report':'pending metadata extraction; no claim of unseen scenes until measured',
      'training_repeated':False,'architecture_selection_allowed':False}
    p=OUT/'fixed_manifest.json'; p.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:manifest[k] for k in ('status','selected_counts_by_class','cache_membership_counts','val_local_metadata_availability','train_val_flight_overlap_count')},indent=2))
if __name__=='__main__': main()
