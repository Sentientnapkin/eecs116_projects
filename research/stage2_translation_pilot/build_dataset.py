#!/usr/bin/env python3
"""Bounded finite displacement materialization using frozen stage-2 flight IDs."""
import hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
PROJECT=D.parents[1]
MANIFEST=D/'fixed_manifest.json'
OUT=D/'data'
LABELS=PROJECT/'research/stage1_20261128/translation_pose_labels/build_labels.py'
MAX_BYTES=1_000_000_000
MAX_REMOTE=384_000_000
MAX_PER_ARCHIVE=8_000_000

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(p,obj):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n');os.replace(tmp,p)
def load_module(path):
 spec=importlib.util.spec_from_file_location('stage1_label_builder',path);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);return mod

def main():
 m=json.loads(MANIFEST.read_text()); mh=sha(MANIFEST)
 if m.get('status')!='frozen_before_training': raise RuntimeError('manifest not frozen')
 records=m['train']+m['val']; ids=[r['id'] for r in records]
 if len(ids)!=120 or len(ids)!=len(set(ids)): raise RuntimeError('expected 120 unique selected flights')
 if len({r['id'] for r in m['train']}&{r['id'] for r in m['val']}): raise RuntimeError('flight split collision')
 for r in records:
  p=Path(r['cache_path'])
  if not p.is_file(): raise RuntimeError(f"missing exact cache member: {r['id']}")
  with np.load(p,allow_pickle=False) as z:
   if not {'frames0','frames2','Tbc','K'}.issubset(z.files): raise RuntimeError(f"{r['id']}: missing cache fields")
   if z['frames0'].shape[1:]!=(96,128): raise RuntimeError(f"{r['id']}: cached image pixels wrong: {z['frames0'].shape}")
 # Byte cap on the new immutable shards before spending network reads.
 estimate=sum(Path(r['cache_path']).stat().st_size+1_500_000 for r in records)
 if estimate>MAX_BYTES: raise RuntimeError(f'conservative materialization estimate {estimate} exceeds {MAX_BYTES}')
 OUT.mkdir(parents=True,exist_ok=True)
 b=load_module(LABELS)
 b.REMOTE_GLOBAL_LIMIT=MAX_REMOTE;b.PER_ARCHIVE=MAX_PER_ARCHIVE
 remote=[0];fs=None;allbytes=0; receipt={'status':'building','manifest_sha256':mh,'records':{},'selected':{'train':[r['id'] for r in m['train']],'val':[r['id'] for r in m['val']]},'protected_test745_opened':False,'test745_opened':False,'range_limit_bytes':MAX_REMOTE,'per_archive_range_limit_bytes':MAX_PER_ARCHIVE,'materialization_limit_bytes':MAX_BYTES}
 try:
  for split in ('train','val'):
   for r in m[split]:
    ep,src,fs=b.source_episode(r,split,fs,remote)
    payload,dropped=b.build_flight(ep,r,split)
    # Roster metadata and parsed source environment are receipts only, never model input.
    cfg=ep.config if isinstance(ep.config,dict) else {}
    env={k:cfg.get(k) for k in ('scene','scene_id','scene_name','environment','mesh','world','catalog','setting_class','episode') if k in cfg}
    src.update({'split':split,'setting_class':r['setting_class'],'scene':r.get('scene'),'scene_variant':r.get('scene_variant'),
      'roster_environment_keys':{k:r.get(k) for k in ('catalog','scene','scene_variant','motion_style','regime')},
      'episode_environment_config':env,'frames':int(len(payload['images0'])),'examples':int(len(payload['input_frame_index_a'])),'dropped_counts':dropped,
      'cache_endpoint_mapping':'frames0 index j -> raw source frame 5*j; K5=+1 phase0 anchor; K10=+2 phase0 anchors',
      'cached_pixel_resolution':[128,96],'calibration_resolution_note':'K is stored at 128x96 calibration scale; cache frames0 are direct 128x96 images; no additional resize or half-scale transform'})
    receipt['records'][r['id']]=src
    path=OUT/f'{split}_{r["id"]}.npz';np.savez_compressed(path,**payload);allbytes+=path.stat().st_size
    if allbytes>MAX_BYTES: raise RuntimeError(f'materialization cap exceeded: {allbytes}')
  overlap_ids=set(m['train'][i]['id'] for i in range(len(m['train']))) & set(m['val'][i]['id'] for i in range(len(m['val'])))
  # Report scenes and scene variants by split; environment names may be generic and are not assumed to be disjoint.
  def envs(rs,key): return sorted({str(x.get(key,'')) for x in rs if x.get(key) not in (None,'')})
  trscene=set(envs(m['train'],'scene')); vascene=set(envs(m['val'],'scene'))
  trvar=set(envs(m['train'],'scene_variant')); vavar=set(envs(m['val'],'scene_variant'))
  receipt.update(status='labels_ready',remote_range_bytes=remote[0],output_bytes=allbytes,conservative_estimated_bytes=estimate,
   actual_examples_written={s:sum(v['examples'] for v in receipt['records'].values() if v['split']==s) for s in ('train','val')},
   split_audit={'flight_overlap_count':len(overlap_ids),'train_scene_values':sorted(trscene),'val_scene_values':sorted(vascene),'scene_value_overlap':sorted(trscene&vascene),
     'train_scene_variant_values':sorted(trvar),'val_scene_variant_values':sorted(vavar),'scene_variant_overlap':sorted(trvar&vavar),
     'interpretation':'overlap is reported descriptively; no guarantee of scene independence, especially where scene names are generic'},
   label_definition='R_world_body(t0).T @ (p_world_body(t1)-p_world_body(t0)); exact finite body displacement labels for K5 and K10',
   input_contract='Only cached images0 endpoints, physical IMU summary/raw interval, dt/horizon, and calibration enter models; GT arrays are label-only',
   horizons_frames={'5':5,'10':10},frame_rate_hz=20,test745_accessed=False,
   source_hashes={'builder_sha256':sha(Path(__file__)),'label_builder_sha256':sha(LABELS),'manifest_sha256':mh},
   shard_sha256={p.name:sha(p) for p in sorted(OUT.glob('*.npz'))})
  atomic_json(D/'metadata_join_receipt.json',receipt)
  atomic_json(D/'status.json',{'status':'labels_ready','manifest_sha256':mh,'actual_examples_written':receipt['actual_examples_written'],'output_bytes':allbytes,'remote_range_bytes':remote[0],'train_val_overlap':receipt['split_audit'],'test745_accessed':False})
  print(json.dumps({k:receipt[k] for k in ('status','actual_examples_written','output_bytes','remote_range_bytes','split_audit')},indent=2))
 except Exception as e:
  atomic_json(D/'status.json',{'status':'failed','manifest_sha256':mh,'error':repr(e),'remote_range_bytes':remote[0],'output_bytes':allbytes,'test745_accessed':False})
  raise
if __name__=='__main__':main()
