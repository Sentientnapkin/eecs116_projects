#!/usr/bin/env python3
"""Build local-only validation rotation labels and scene-overlap manifest."""
import json, os, sys, tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np

from r4_rotation_labels import (GEN3, CACHE, KEEP, ROOT, read_episode,
                                make_metadata_zip, rotation_labels, atomic_json)

TRAIN_MANIFEST=Path('/data/backups/rganapa/Sebastian/tmp/r4_rotation_labels_128/train_manifest.json')
TRAIN_META=CACHE/'train_meta.jsonl'
UP=GEN3/'out/up'
OUT=Path('/data/backups/rganapa/Sebastian/tmp/r4_rotation_labels_128/val')
CAP_PER_CLASS=8

def scene_key(d):
    if d.get('glb'): return 'glb:'+Path(d['glb']).name
    return str(d.get('catalog',''))+':'+str(d.get('scene',''))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    tm={json.loads(s)['id']:json.loads(s) for s in TRAIN_META.open()}
    train_ids=json.load(TRAIN_MANIFEST.open())['records']
    train_scenes={scene_key(tm[i]) for i in train_ids if i in tm}
    val=[]
    for zp in sorted(KEEP.glob('s3v3va-*.zip')):
        eid=zp.stem; cp=CACHE/'val'/f'{eid}.npz'; mp=UP/f'{eid}.json'
        if not cp.is_file() or not mp.is_file(): continue
        d=json.load(mp.open())
        if d.get('split')!='val' or d.get('roster_version') not in (3,'3'): continue
        d['_zip']=str(zp);d['_scene_key']=scene_key(d);d['_proxy_disjoint']=d['_scene_key'] not in train_scenes
        val.append(d)
    byclass=defaultdict(list)
    for d in val: byclass[d.get('setting_class','')].append(d)
    # First take one flight per previously unseen scene, round-robin by class.
    selected=[]; selected_ids=set(); class_counts=defaultdict(int); used_scene=set()
    for cls in sorted(byclass): byclass[cls].sort(key=lambda d:(not d['_proxy_disjoint'],d['_scene_key'],d['id']))
    # Unseen-scene pass (one flight per scene), then fill each class from any
    # remaining scene with one episode per flight; every overlap is recorded.
    for unseen_only in (True,False):
        moved=True
        while moved and len(selected)<3*CAP_PER_CLASS:
            moved=False
            for cls in ('forest','room','warehouse'):
                if class_counts[cls]>=CAP_PER_CLASS: continue
                for d in byclass.get(cls,[]):
                    if d['id'] in selected_ids or (unseen_only and not d['_proxy_disjoint']): continue
                    if unseen_only and d['_scene_key'] in used_scene: continue
                    selected.append(d);selected_ids.add(d['id']);class_counts[cls]+=1
                    used_scene.add(d['_scene_key']);moved=True;break
    if len(selected)<3*CAP_PER_CLASS:
        # Fill shortages from additional cached local validation flights, marked
        # with their scene overlap; never download an archive.
        for cls in ('forest','room','warehouse'):
            for d in byclass.get(cls,[]):
                if class_counts[cls]>=CAP_PER_CLASS:break
                if d['id'] in selected_ids:continue
                selected.append(d);selected_ids.add(d['id']);class_counts[cls]+=1
    if len(selected)<12: raise RuntimeError(f'insufficient local val flights: {class_counts}')
    for n,d in enumerate(selected):
        eid=d['id'];dst=OUT/(eid+'.npz')
        if dst.exists():continue
        tmp=OUT/(eid+'.metadata.tmp.zip')
        try:
            metadata_bytes=make_metadata_zip(d['_zip'],tmp)
            ep=read_episode(tmp,frames='none')
            ia,ib,R=rotation_labels(ep,0)
            np.savez_compressed(str(dst)+'.tmp.npz',anchor_a=ia,anchor_b=ib,R_gt=R,
                 times_a=np.asarray(ep.frame_times)[ia],times_b=np.asarray(ep.frame_times)[ib])
            os.replace(str(dst)+'.tmp.npz',dst)
            print(json.dumps({'progress':n+1,'total':len(selected),'id':eid,'class':d['setting_class'],
                'scene':d['_scene_key'],'proxy_disjoint':d['_proxy_disjoint'],'pairs':len(R),'local_metadata_bytes':metadata_bytes}),flush=True)
        finally: tmp.unlink(missing_ok=True)
    rec=[]
    for d in selected:
        rec.append({'id':d['id'],'class':d['setting_class'],'scene_key':d['_scene_key'],
            'proxy_key_disjoint_from_train':d['_proxy_disjoint'],'catalog':d.get('catalog'),'scene':d.get('scene'),
            'scene_variant':d.get('scene_variant'),'local_zip':d['_zip']})
    result={'status':'labels_ready','source':'local gen3/out/keep only','selected':len(selected),
       'class_counts':dict(class_counts),'train_unique_scenes':len(train_scenes),
       'scene_key_method':'proxy = GLB basename when present, otherwise catalog+scene string',
       'geometric_disjointness_verified':False,
       'proxy_disjoint_scene_counts':{c:sum(x['class']==c and x['proxy_key_disjoint_from_train'] for x in rec) for c in ('forest','room','warehouse')},
       'proxy_disjoint_unique_scenes':{c:len({x['scene_key'] for x in rec if x['class']==c and x['proxy_key_disjoint_from_train']}) for c in ('forest','room','warehouse')},
       'records':rec}
    atomic_json(OUT/'val_manifest.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2),flush=True)
if __name__=='__main__':main()
