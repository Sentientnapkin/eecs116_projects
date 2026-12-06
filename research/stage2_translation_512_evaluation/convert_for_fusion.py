#!/usr/bin/env python3
"""Validate scaling predictions against the frozen reference before harness conversion."""
import argparse, collections, hashlib, json, math, os
from pathlib import Path
H=Path(__file__).resolve().parent; ROOT=H.parents[1]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--checkpoint-status',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 src=Path(a.predictions); d=json.loads(src.read_text()); ref=json.loads((ROOT/'research/stage2_translation_adapter/artifacts/val_predictions.json').read_text()); st=json.loads(Path(a.checkpoint_status).read_text())
 def require(x,msg):
  if not x: raise RuntimeError(msg)
 require(d.get('schema')=='stage2-scaling-causal-predictions-v1' and d.get('split')=='frozen-24-VAL','source schema or split')
 require(ref.get('schema')=='causal-finite-relative-translation-v1' and ref.get('split')==d['split'],'reference schema or split')
 require(st.get('status')=='training_complete' and st.get('epoch_completed')==200 and st.get('best_checkpoint_sha256')==d.get('checkpoint_sha256')==sha(d['checkpoint_path']),'checkpoint provenance')
 require(d.get('records_sha256')==sha(src.parent/'records/original24_records.json'),'records provenance')
 require(len(d.get('flight_ids',[]))==24 and sorted(d['flight_ids'])==sorted(ref['flight_ids']) and len(set(d['flight_ids']))==24,'flight IDs')
 require(not d.get('skipped_rows') and not ref.get('skipped_rows'),'skipped rows')
 rows=d['rows']; rr=ref['rows']; require(len(rows)==d['row_count']==len(rr)==ref['row_count']==11448,'row count')
 key=lambda r:(r['flight_id'],tuple(r['raw_indices']),r['horizon_frames'])
 rm={key(r):r for r in rr}; cm={key(r):r for r in rows}; require(len(rm)==len(rr) and len(cm)==len(rows) and rm.keys()==cm.keys(),'unique pair coverage')
 counts=collections.Counter(r['flight_id'] for r in rows); require(dict(counts)==d['flight_pair_counts'] and set(counts.values())=={477},'per-flight counts')
 for k,r in cm.items():
  q=rm[k]; a0,b=r['raw_indices']; h=r['horizon_frames']; y=r['prediction_body_m']
  require(h in (5,10) and b-a0==h and r['frame_pair']==[a0,b] and all(r[z]==q[z] for z in ('cache_indices','frame_pair','timestamps_s','input_sha256')),'row semantics or input mismatch: '+str(k))
  require(len(y)==3 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in y),'invalid body displacement: '+str(k))
 for eid in counts:
  k10=[r for r in rows if r['flight_id']==eid and r['horizon_frames']==10 and r['raw_indices'][1]%10==0]
  require(sorted(r['raw_indices'][1] for r in k10)==list(range(10,1200,10)),'fusion pair schedule: '+eid)
 out=dict(d);out['schema']='causal-finite-relative-translation-v1';out['conversion_provenance']={'source_schema':d['schema'],'source_path':str(src.resolve()),'source_sha256':sha(src),'reference_sha256':sha(ROOT/'research/stage2_translation_adapter/artifacts/val_predictions.json'),'validated_pairs':len(rows),'input_hash_mismatches':0,'fusion_pairs_per_flight':119,'semantics':'raw older-body-frame displacement in metres; no bias or covariance correction'}
 path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
 print(json.dumps(out['conversion_provenance'],indent=2))
if __name__=='__main__':main()
