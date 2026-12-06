#!/usr/bin/env python3
"""Single isolated renderer process; metadata-only input, no RGB rerender."""
import argparse, importlib.util, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--request',required=True);a=ap.parse_args()
    request=json.loads(Path(a.request).read_text())
    source=HERE.parent/'stage2_depth_data/prepare_depth.py'
    spec=importlib.util.spec_from_file_location('depth_render_reuse',source)
    renderer=importlib.util.module_from_spec(spec);spec.loader.exec_module(renderer)
    row=request['row'];split=row['split'];eid=row['id']
    if split not in ('train','val') or not eid.startswith(('s3tr-','s3v3tr-') if split=='train' else ('s3v3va-',)):
        raise RuntimeError('invalid membership')
    ep=renderer.read_episode(Path(request['metadata']),frames='none')
    if ep.config.get('episode',{}).get('name') != eid:
        raise RuntimeError('metadata ID mismatch')
    raw=str(ep.meta.get('flight',{}).get('glb') or ep.meta.get('spawn',{}).get('scene') or '').removeprefix('conta:')
    if not Path(raw).is_file() and not (renderer.ROOT/'gen/conta'/raw).is_file():
        raise RuntimeError('scene geometry not cached; bounded pipeline does not download unknown-size meshes: '+raw)
    out=Path(request['out']);out.mkdir(parents=True,exist_ok=True)
    receipt=renderer.render_train(row,ep,{'source':'metadata-only archive',
        'path':request['metadata'],'sha256':renderer.sha256(Path(request['metadata']))},out,split)
    receipt['asset_key']=row['asset_key'];receipt['supervision']='sharp mid-exposure optical Z, paired with cached blurred grayscale'
    renderer.atomic_json(out/(eid+'.json'),receipt)
    print(json.dumps({'id':eid,'status':'complete','label_sha256':receipt['label_sha256']}),flush=True)

if __name__=='__main__':main()
