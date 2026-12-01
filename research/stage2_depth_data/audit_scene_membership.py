#!/usr/bin/env python3
"""Join manifest membership to episode asset IDs without rendering or RGB reads."""
import hashlib, json, os, sys, zipfile
from pathlib import Path

ROOT=Path('/data/backups/rganapa/Sebastian'); PROJECT=ROOT/'eecs116_projects'
HERE=Path(__file__).resolve().parent; GEN3=ROOT/'gen3'; CACHE=GEN3/'agents/net/cache'
REMOTE_PREFIX='datasets/SentientNapkin/viobench-stage3/'
LIMIT_PER_ARCHIVE=8_000_000; LIMIT_GLOBAL=128_000_000
sys.path.insert(0,str(PROJECT/'research/round4_20261127/rotation_learning'))
from r4_rotation_labels import RangeFile, make_metadata_zip
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def asset(ep):
    meta=ep.meta; flight=meta.get('flight',{}); spawn=meta.get('spawn',{})
    raw=flight.get('glb') or spawn.get('scene')
    if not raw: raise RuntimeError(f"{ep.name}: no scene/asset key in episode metadata")
    raw=str(raw)
    # GLB paths are keyed by content digest when available; conta assets retain
    # their opaque content ID. Roster display names are deliberately not keys.
    p=Path(raw)
    if p.is_file():
        return {'asset_key':'sha256:'+sha(p),'asset_source':raw,'asset_basis':'GLB content SHA256'}
    if raw.startswith('conta:'):
        raw=raw[len('conta:'):]
    if len(raw)==40 and all(c in '0123456789abcdef' for c in raw.lower()):
        local=ROOT/'gen/conta'/raw
        if local.is_file(): return {'asset_key':'sha256:'+sha(local),'asset_source':str(local),'asset_basis':'cached conta content SHA256'}
        return {'asset_key':'conta:'+raw.lower(),'asset_source':raw,'asset_basis':'opaque conta asset ID'}
    return {'asset_key':'path:'+str(p.resolve()),'asset_source':raw,'asset_basis':'episode GLB path'}

def main():
    gate=os.popen(f"{sys.executable} {PROJECT}/research/stage1_20261128/storage/capacity_gate.py check").read().strip()
    if not gate.startswith('OK:'): raise RuntimeError('capacity gate: '+gate)
    manifest=json.loads((HERE/'manifest.json').read_text())
    rows=[json.loads(s) for s in (CACHE/'train_meta.jsonl').read_text().splitlines()]
    byid={r['id']:r for r in rows}
    train=[]
    for m in manifest['train_membership']:
        row=byid[m['id']]
        if row.get('split')!='train' or str(row.get('roster_version'))!='3' or row.get('quality')!='ok':
            raise RuntimeError('TRAIN roster mismatch '+m['id'])
        if sha(CACHE/'train'/f"{m['id']}.npz") != m['cached_rgb_sha256']:
            raise RuntimeError('cached RGB changed since manifest '+m['id'])
        train.append(row)
    sys.path.append(str(ROOT/'venv-teacher/lib/python3.12/site-packages'))
    from huggingface_hub import HfFileSystem
    fs=HfFileSystem(); total=0; records=[]
    for split,items in [('train',train),('val',manifest['val'])]:
        for row in items:
            eid=row['id']; tmp=HERE/f'.audit-{eid}.metadata.zip'
            if split=='train':
                path=REMOTE_PREFIX+row['path']; info=fs.info(path)
                expected=row.get('sha256',''); lfs=getattr(info.get('lfs'),'sha256',None)
                if expected and lfs and expected!=lfs: raise RuntimeError('HF checksum mismatch '+eid)
                def count(n):
                    nonlocal total
                    total += n
                    if total>LIMIT_GLOBAL: raise RuntimeError('global metadata-range cap exceeded')
                rf=RangeFile(fs,path,int(info['size']),LIMIT_PER_ARCHIVE,count)
                try:
                    uncompressed=make_metadata_zip(rf,tmp)
                    if rf.nread>LIMIT_PER_ARCHIVE: raise RuntimeError('per archive cap exceeded '+eid)
                    ep=read_episode(tmp,frames='none')
                finally: tmp.unlink(missing_ok=True)
                ranged=rf.nread
            else:
                src=Path(row['source_zip'])
                if sha(src)!=row['zip_sha256']: raise RuntimeError('VAL ZIP changed '+eid)
                try:
                    uncompressed=make_metadata_zip(src,tmp); ep=read_episode(tmp,frames='none')
                finally: tmp.unlink(missing_ok=True)
                ranged=0
            a=asset(ep)
            splitcache=CACHE/split/f'{eid}.npz'
            if not splitcache.is_file(): raise RuntimeError('missing cached RGB '+eid)
            records.append({'id':eid,'split':split,'class':row.get('setting_class'),
                'roster_scene':row.get('scene'),'episode_asset':a['asset_key'],
                'asset_basis':a['asset_basis'],'asset_source':a['asset_source'],
                'asset_sha256_if_archive':row.get('sha256') if split=='train' else None,
                'metadata_range_bytes':ranged,'metadata_uncompressed_bytes':uncompressed,
                'cached_rgb_sha256':sha(splitcache)})
    ts={r['episode_asset'] for r in records if r['split']=='train'}
    vs={r['episode_asset'] for r in records if r['split']=='val'}
    overlap=sorted(ts&vs)
    bysplit={s:sorted({r['episode_asset'] for r in records if r['split']==s}) for s in ('train','val')}
    result={'status':'complete','capacity_gate':gate,'train_count':len(train),'val_count':len(manifest['val']),
        'metadata_range_bytes_train_only':total,'range_caps_bytes':{'per_archive':LIMIT_PER_ARCHIVE,'global':LIMIT_GLOBAL},
        'asset_key_method':'episode flight.glb content SHA when local; else spawn scene opaque conta ID; roster display labels are not identities',
        'train_asset_count':len(ts),'val_asset_count':len(vs),'asset_overlap_count':len(overlap),
        'asset_overlap':overlap,'asset_disjoint':not overlap,
        'interpretation':'Asset-disjoint only for normalized keys resolved here; opaque IDs without content mapping remain unresolved.',
        'test745_opened':False,'rgb_members_read':False,'renderer_started':False,'records':records}
    p=HERE/'scene_membership_audit.json'; q=p.with_suffix('.tmp'); q.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n'); q.replace(p)
    print(json.dumps({k:result[k] for k in ('status','train_count','val_count','metadata_range_bytes_train_only','train_asset_count','val_asset_count','asset_overlap_count','asset_disjoint','test745_opened')},indent=2))
if __name__=='__main__':main()
