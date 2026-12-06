#!/usr/bin/env python3
"""Freeze explicit original24 and CAL24 record manifests for one model."""
import argparse,hashlib,json,os
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--data-manifest',required=True); ap.add_argument('--data-root',required=True); ap.add_argument('--out-dir',required=True); a=ap.parse_args()
 data_manifest=Path(a.data_manifest); root=Path(a.data_root); out=Path(a.out_dir)
 d=json.loads(data_manifest.read_text()); p=json.loads((ROOT/'research/stage2_translation_pilot/fixed_manifest.json').read_text()); expected={str(x['id']) for x in p['val']}
 records=d.get('data_shards',{}).get('val')
 if records is None: records=d.get('val')
 if records is None and isinstance(d.get('val_ids'),list):
  records=[{'id':eid,'path':f'data/val/{eid}.npz','setting_class':{'fo':'forest','ro':'room','wa':'warehouse'}.get(str(eid).split('-')[1])} for eid in d['val_ids']]
 if records is None: raise RuntimeError('model manifest has no VAL records')
 byid={str(r.get('id',r.get('flight_id'))):r for r in records}
 if not expected.issubset(byid): raise RuntimeError(f'{a.model}: original fixed VAL24 missing from this model VAL: {sorted(expected-set(byid))[:5]}')
 selected=[]
 for eid in sorted(expected):
  r=byid[eid]; raw=r.get('path',r.get('shard',r.get('shard_path')))
  if not raw: raw=f'data/val/{eid}.npz'
  path=Path(raw); path=path if path.is_absolute() else root/path
  path=path.resolve()
  if not path.is_file(): raise RuntimeError(f'{a.model}: missing VAL shard {path}')
  selected.append({'id':eid,'path':str(path),'setting_class':r.get('setting_class')})
 cal=json.loads((ROOT/'research/measurement_calibration_round2/cal24_manifest.json').read_text())
 if cal.get('status')!='frozen_before_target_access': raise RuntimeError('CAL24 manifest is not frozen')
 if expected & {str(r['id']) for r in cal['cal24']}: raise RuntimeError('CAL24 overlaps original frozen VAL24')
 calroot=ROOT/'research/measurement_calibration_round2/data'
 calrecs=[]
 for r in cal['cal24']:
  path=calroot/f"{r['id']}.npz"
  if not path.is_file(): raise RuntimeError(f'missing CAL24 materialization {path}')
  calrecs.append({'id':r['id'],'path':str(path),'setting_class':r['setting_class']})
 out.mkdir(parents=True,exist_ok=True)
 payloads={'original24_records.json':selected,'cal24_records.json':calrecs}
 for name,rows in payloads.items():
  q=out/name; tmp=q.with_suffix('.tmp');tmp.write_text(json.dumps(rows,indent=2)+'\n');os.replace(tmp,q)
 receipt={'model':a.model,'model_manifest':str(data_manifest.resolve()),'model_manifest_sha256':sha(data_manifest),'pilot_fixed_val_ids_sha256':hashlib.sha256('\n'.join(sorted(expected)).encode()).hexdigest(),'original24_ids':sorted(expected),'original24_count':len(selected),'cal24_manifest_sha256':sha(ROOT/'research/measurement_calibration_round2/cal24_manifest.json'),'cal24_count':len(calrecs),'original24_records_sha256':sha(out/'original24_records.json'),'cal24_records_sha256':sha(out/'cal24_records.json'),'test745_opened':False}
 (out/'records_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({'model':a.model,'original24':len(selected),'cal24':len(calrecs),'receipt':str(out/'records_receipt.json')},indent=2))
if __name__=='__main__':main()
