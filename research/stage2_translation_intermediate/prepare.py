#!/usr/bin/env python3
"""Build isolated gyro-prefix copies of the frozen balanced pilot."""
import hashlib, json, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / 'stage2_translation_pilot'
CACHE = Path('/data/backups/rganapa/Sebastian/gen3/agents/net/cache')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    src=json.loads((PILOT/'fixed_manifest.json').read_text())
    out={'schema_version':1,'provenance':'frozen balanced stage2_translation_pilot fixed_manifest.json; no unseen-scene claim',
         'test745_accessed':False,'scene_independence':'unknown; no unseen-scene claim','data_shards':{'train':[],'val':[]}}
    for split in ('train','val'):
        (HERE/'data'/split).mkdir(parents=True,exist_ok=True)
        for rec in src[split]:
            ident=rec['id']; inpath=PILOT/'data'/f'{split}_{ident}.npz'
            sensor=CACHE/split/(ident+'.npz')
            with np.load(inpath,allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
            with np.load(sensor,allow_pickle=False) as z:
                gyro=np.asarray(z['Rcum0'],dtype=np.float32).reshape(-1,3,3)
            if gyro.shape != (240,3,3) or not np.isfinite(gyro).all(): raise ValueError(f'{ident}: bad Rcum0 {gyro.shape}')
            arrays['input_gyro_prefix_rotation_body']=gyro
            p=HERE/'data'/split/(ident+'.npz')
            np.savez_compressed(p,**arrays)
            out['data_shards'][split].append({'path':str(p.resolve()),'id':ident,'setting_class':rec['setting_class'],'sha256':sha(p)})
    allids=[{x['id'] for x in out['data_shards'][s]} for s in ('train','val')]
    if len(out['data_shards']['train'])!=96 or len(out['data_shards']['val'])!=24 or allids[0]&allids[1]: raise ValueError('frozen membership gate failed')
    out['membership_counts']={'train':96,'val':24}
    (HERE/'data_manifest.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'status':'prepared','train':96,'val':24,'bytes':sum(x['path'] and os.path.getsize(x['path']) for s in out['data_shards'].values() for x in s)}))
if __name__=='__main__': main()
