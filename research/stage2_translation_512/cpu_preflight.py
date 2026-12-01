#!/usr/bin/env python3
import collections, importlib.util, json, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import training as tr
import torch
m,mp,train=tr.read_manifest(HERE,'train');_,_,val=tr.read_manifest(HERE,'val',mp)
old=json.loads((HERE.parent/'stage2_translation_intermediate/data_manifest.json').read_text())['data_shards']
old_train={r['id'] for r in old['train']}; old_val={r['id'] for r in old['val']}
if not old_train <= {r['id'] for r in train}:raise RuntimeError('missing old 96 train IDs')
if old_val != {r['id'] for r in val}:raise RuntimeError('original 24 validation IDs changed')
store=tr.ShardStore(8);store.require_gyro_prefix=True
for split,records in [('train',train),('val',val)]:
 for rec in records:
  a=store.get(rec)
  if 'input_gyro_prefix_rotation_body' not in a:raise RuntimeError(f"{rec['id']}: missing true sensor gyro prefix")
print('all_manifest_shards_schema_and_hashes_ok',len(train),len(val),flush=True)
norm=tr.train_normalization(train,store)
refs=tr.reference_order(train,'train',116)[:128]
x,aux,y=tr.make_batch(torch,store,train,refs,norm,'cpu',use_amp=False)
model=tr.build_model(torch)
with torch.no_grad(): pred=model(x,aux)
if pred.shape!=(len(refs),3) or not torch.isfinite(pred).all():raise RuntimeError('CPU real-data model forward failed')
print(json.dumps({'status':'cpu_real_data_preflight_passed','train_flights':len(train),'val_flights':len(val),'train_class_counts':m['class_counts']['train'],'val_class_counts':m['class_counts']['val'],'retained_old96':len(old_train),'same_original_val24':True,'examples_normalized':norm['count'],'cpu_batch_shape':[int(x.shape[0]),int(aux.shape[1]),int(y.shape[1])],'output_shape':list(pred.shape),'gyro_prefix_required':True,'test745_opened':False},indent=2))
