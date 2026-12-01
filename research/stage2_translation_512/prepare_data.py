#!/usr/bin/env python3
"""Build isolated 512-flight translation set from frozen local metadata/cache only."""
import collections, hashlib, importlib.util, json, os, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
TEACHER=Path('/data/backups/rganapa/Sebastian')
CACHE=TEACHER/'gen3/agents/net/cache'
DEPTH=ROOT/'research/stage2_depth_full'
FULL=ROOT/'research/stage2_translation_full'
INTER=ROOT/'research/stage2_translation_intermediate'
LABEL=ROOT/'research/stage1_20261128/translation_pose_labels/build_labels.py'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(p,obj):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n');os.replace(t,p)
def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
# Existing 96 and exact validation membership are immutable source shards.
old=json.loads((INTER/'data_manifest.json').read_text())['data_shards']
train_old=old['train']; val=old['val']
counts=collections.Counter(x['setting_class'] for x in train_old)
target={'forest':171,'room':171,'warehouse':170}
rows=json.loads((DEPTH/'membership_expanded.json').read_text())['train']
# Keep old IDs, then select distinct roster IDs to the frozen 139/139/138 distribution.
selected=list(train_old)
for cls in ('forest','room','warehouse'):
 need=target[cls]-counts[cls]
 candidates=[r for r in rows if r['setting_class']==cls and r['id'] not in {x['id'] for x in selected}]
 if len(candidates)<need: raise RuntimeError(f'insufficient candidates for {cls}: need {need}, have {len(candidates)}')
 selected.extend({'id':r['id'],'setting_class':cls,'path':str(HERE/'data/train'/f"{r['id']}.npz"),'source':'depth_full expanded balanced roster'} for r in candidates[:need])
if len(selected)!=512: raise RuntimeError(f'expected 512; got {len(selected)}')
# Protect frozen evaluation IDs and prohibit cross-split overlap.
protected=set()
for fn in ('screen_manifest.json','confirm_manifest.json'):
 p=TEACHER/'gen3/research/round4_20261127/strong'/fn
 protected.update(x['id'] for x in json.loads(p.read_text()))
train_ids={x['id'] for x in selected}; val_ids={x['id'] for x in val}
if train_ids&protected or train_ids&val_ids or len(train_ids)!=512 or len(val_ids)!=24: raise RuntimeError('split/protected-ID audit failed')
# Freeze membership before materializing any selected output.
manifest={'schema_version':1,'status':'frozen_before_materialization','provenance':'old 96 enriched intermediate shards plus 416 distinct balanced depth_full expanded roster candidates; metadata ZIPs already cached locally','data_shards':{'train':[],'val':[]},'membership_counts':{'train':512,'val':24},'class_counts':{'train':dict(collections.Counter(x['setting_class'] for x in selected)),'val':dict(collections.Counter(x['setting_class'] for x in val))},'test745_opened':False,'protected_ids_excluded':True,'scene_independence':'unknown; no unseen-scene claim','validation_provenance':'exact original fixed 24 intermediate validation IDs; development checkpoint selection only'}
# Materialize existing shard links and hash-provenance records.
for rec in selected:
 fid=rec['id']; dest=HERE/'data/train'/f'{fid}.npz'
 if rec.get('path') and Path(rec['path']).is_file() and Path(rec['path']).resolve()!=dest.resolve():
  src=Path(rec['path']).resolve()
  if not dest.exists(): dest.symlink_to(src)
 if not dest.is_file():
  roster=next(r for r in rows if r['id']==fid)
  metadata=Path(roster['metadata'])
  if not metadata.is_file():
   metadata=DEPTH/'metadata/train'/f'{fid}.metadata.zip'
  if not metadata.is_file(): metadata=FULL/'metadata/train'/f'{fid}.metadata.zip'
  cache=CACHE/'train'/f'{fid}.npz'
  if not metadata.is_file() or not cache.is_file(): raise RuntimeError(f'{fid}: cached metadata or sensor image cache unavailable')
  # Use official metadata-only episode reader and official stage-1 label builder.
  from viobench.tools.datasets.storage import read_episode
  ep=read_episode(metadata,frames='none')
  cfg=ep.config if isinstance(ep.config,dict) else {}
  episode=cfg.get('episode',{}).get('name'); flight=cfg.get('meta',{}).get('flight',{}).get('id')
  if fid not in (episode,flight): raise RuntimeError(f'{fid}: metadata episode ID mismatch {episode!r}/{flight!r}')
  builder=module(LABEL,'translation512_label_builder')
  builder.CACHE=CACHE
  payload,dropped=builder.build_flight(ep,{'id':fid},'train')
  with np.load(cache,allow_pickle=False) as z: prefix=np.asarray(z['Rcum0'],dtype=np.float32).reshape(-1,3,3).copy()
  if len(prefix)!=len(payload['images0']) or not np.isfinite(prefix).all(): raise RuntimeError(f'{fid}: invalid sensor gyro prefix')
  K=np.asarray(payload['calibration_K_128'],dtype=np.float64)
  if K.shape==(4,):
   fx,fy,cx,cy=K;K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],dtype=np.float64)
  if K.shape!=(3,3):raise RuntimeError(f'{fid}: invalid K')
  payload['calibration_K_128']=K
  payload['input_gyro_prefix_rotation_body']=prefix
  payload['input_gyro_prefix_provenance']=np.array('measured gyro only; learned_c/prep2.py Rc[idx_end]; raw-frame phase0')
  tmp=dest.with_suffix('.npz.tmp')
  with open(tmp,'wb') as f:np.savez_compressed(f,**payload);f.flush();os.fsync(f.fileno())
  os.replace(tmp,dest)
 print('train',fid,flush=True)
 rec['path']=str(dest.resolve());rec['sha256']=sha(dest);manifest['data_shards']['train'].append({k:rec[k] for k in ('id','setting_class','path','sha256')})
for rec in val:
 fid=rec['id']; src=Path(rec['path']).resolve(); dest=HERE/'data/val'/f'{fid}.npz'
 if not dest.exists():dest.symlink_to(src)
 if not dest.is_file():raise RuntimeError(f'{fid}: original validation shard missing')
 manifest['data_shards']['val'].append({'id':fid,'setting_class':rec['setting_class'],'path':str(dest.resolve()),'sha256':sha(dest)})
# Explicit records of data ancestry and immutable preprocessing implementation.
atomic_json(HERE/'data_manifest.json',manifest)
atomic_json(HERE/'source_provenance.json',{'old96_manifest_sha256':sha(INTER/'data_manifest.json'),'depth_membership_expanded_sha256':sha(DEPTH/'membership_expanded.json'),'label_builder_sha256':sha(LABEL),'data_pipeline_sha256':sha(FULL/'data_pipeline.py'),'preprocessing':'official build_flight; exact raw gyro Rcum0 prefix; unchanged labels/model preprocessing','metadata_reads':'local cached metadata ZIPs only; no network/source helper','train_ids_sha256':hashlib.sha256(('\n'.join(sorted(train_ids))+'\n').encode()).hexdigest(),'val_ids_sha256':hashlib.sha256(('\n'.join(sorted(val_ids))+'\n').encode()).hexdigest(),'class_counts':manifest['class_counts'],'protected_ids_excluded':True,'test745_opened':False,'scene_independence':'unknown; no unseen-scene claim'})
print(json.dumps({'status':'data_ready','membership_counts':manifest['membership_counts'],'class_counts':manifest['class_counts'],'train_ids_sha256':hashlib.sha256(('\n'.join(sorted(train_ids))+'\n').encode()).hexdigest()},indent=2))
