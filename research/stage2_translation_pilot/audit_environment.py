#!/usr/bin/env python3
"""Finalize exact split and environment metadata overlap receipt before training."""
import hashlib,json,os
from pathlib import Path
D=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(p,x):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');os.replace(t,p)
def values(row,split,key):
 vals=[]
 if split=='train':
  v=row.get('roster_environment_keys',{}).get(key)
  if v not in (None,''):vals.append(str(v))
 # Parsed source episode config is considered for both split members.
 v=row.get('episode_environment_config',{}).get(key)
 if v not in (None,''):vals.append(json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else str(v))
 return set(vals)
def main():
 m=json.loads((D/'fixed_manifest.json').read_text());r=json.loads((D/'metadata_join_receipt.json').read_text())
 if r.get('status')!='labels_ready':raise RuntimeError('labels not complete')
 if len(r['records'])!=120:raise RuntimeError(f"expected 120 labeled flights, got {len(r['records'])}")
 train_ids={x['id'] for x in m['train']};val_ids={x['id'] for x in m['val']}
 if train_ids&val_ids or train_ids|val_ids!=set(r['records']):raise RuntimeError('manifest-to-receipt split mismatch')
 if r['remote_range_bytes']>384_000_000 or any(int(x.get('range_bytes',0))>8_000_000 for x in r['records'].values()):raise RuntimeError('HTTP range gate exceeded')
 if r['output_bytes']>1_000_000_000:raise RuntimeError('materialization gate exceeded')
 fields=('scene','scene_variant','scene_id','scene_name','environment','mesh','world','catalog')
 comp={}; available=[]
 for key in fields:
  tv=set();vv=set()
  for eid in train_ids:tv|=values(r['records'][eid],'train',key)
  for eid in val_ids:vv|=values(r['records'][eid],'val',key)
  if tv and vv:
   comp[key]={'train_values':sorted(tv),'val_values':sorted(vv),'exact_value_overlap':sorted(tv&vv),'overlap_count':len(tv&vv)};available.append(key)
  elif tv or vv:
   comp[key]={'train_values':sorted(tv),'val_values':sorted(vv),'exact_value_overlap':None,'overlap_count':'unknown: comparable key missing in one split'}
  else:comp[key]={'train_values':[],'val_values':[],'exact_value_overlap':None,'overlap_count':'unknown: key absent in source metadata'}
 r['split_audit']['flight_overlap_count']=0
 r['split_audit']['environment_overlap']={'by_key':comp,'comparable_keys':available,
  'status':'measured_for_exact_metadata_keys' if available else 'unknown',
  'interpretation':'Exact metadata value overlap is reported for keys present in both splits. Missing or differently encoded keys remain unknown; no unseen-scene claim is made.'}
 r['split_audit']['scene_value_overlap']=(comp.get('scene',{}).get('exact_value_overlap') if comp.get('scene',{}).get('exact_value_overlap') is not None else 'unknown')
 r['split_audit']['scene_variant_overlap']=(comp.get('scene_variant',{}).get('exact_value_overlap') if comp.get('scene_variant',{}).get('exact_value_overlap') is not None else 'unknown')
 r['split_audit']['train_scene_values']=comp['scene']['train_values'];r['split_audit']['val_scene_values']=comp['scene']['val_values']
 r['split_audit']['train_scene_variant_values']=comp['scene_variant']['train_values'];r['split_audit']['val_scene_variant_values']=comp['scene_variant']['val_values']
 r['source_hashes']['environment_audit_sha256']=sha(Path(__file__))
 atomic(D/'metadata_join_receipt.json',r)
 st=json.loads((D/'status.json').read_text());st.update(status='labels_ready_audited',train_val_flight_overlap_count=0,
  environment_overlap=r['split_audit']['environment_overlap'],receipt_sha256=sha(D/'metadata_join_receipt.json'))
 atomic(D/'status.json',st)
 print(json.dumps({'status':st['status'],'environment_overlap':st['environment_overlap']},indent=2))
if __name__=='__main__':main()
