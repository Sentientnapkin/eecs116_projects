#!/usr/bin/env python3
"""Bounded CPU-only frozen epoch 74 evaluation on existing disjoint records."""
import hashlib,json,math,os,subprocess,sys,time,traceback
from pathlib import Path
root=Path(__file__).resolve().parents[3]; out=Path(__file__).resolve().parent
base=root/'research/stage2_translation_512_evaluation'; records=base/'artifacts/512/records'
checkpoint=root/'research/translation_epoch74_vsc/checkpoint/epoch74.pt'
sha='abc342aa87ad6cbc1d4f3bd6f5fa65834179a49a15a005a3f62a438986ad095e'
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def status(state,**kw):
 p=out/'status.json'; t=p.with_suffix('.tmp');t.write_text(json.dumps({'state':state,'updated_unix':time.time(),**kw},indent=2)+'\n');os.replace(t,p)
def run(args):
 print('+',*map(str,args),flush=True);subprocess.run(list(map(str,args)),check=True,timeout=21600,cwd=root)
try:
 assert digest(checkpoint)==sha
 status('running',stage='prediction')
 for split,name in [('frozen-24-VAL','original24'),('frozen-24-CAL','cal24')]:
  pred=out/(name+'_predictions.json'); rec=records/(name+'_records.json')
  run([sys.executable,base/'predict_model.py','--model','full_epoch74','--model-source-root',root/'research/stage2_translation_full','--checkpoint',checkpoint,'--expected-sha256',sha,'--records',rec,'--expected-ids',records/(name+'_ids.json'),'--split',split,'--out',pred,'--batch-size','24','--threads','2'])
  if name=='original24':
   d=json.loads(pred.read_text());ref=json.loads((root/'research/stage2_translation_adapter/artifacts/val_predictions.json').read_text())
   key=lambda r:(r['flight_id'],tuple(r['raw_indices']),r['horizon_frames'])
   a={key(r):r for r in d['rows']};b={key(r):r for r in ref['rows']}
   assert len(a)==len(b)==11448 and a.keys()==b.keys() and d['flight_ids']==ref['flight_ids']
   for k,r in a.items():
    assert all(r[z]==b[k][z] for z in ('cache_indices','frame_pair','timestamps_s','input_sha256'))
    assert all(math.isfinite(v) for v in r['prediction_body_m']) and len(r['prediction_body_m'])==3
   for eid in d['flight_ids']:
    assert sorted(r['raw_indices'][1] for r in d['rows'] if r['flight_id']==eid and r['horizon_frames']==10 and r['raw_indices'][1]%10==0)==list(range(10,1200,10))
   d['schema']='causal-finite-relative-translation-v1';d['conversion_provenance']={'source_schema':'stage2-scaling-causal-predictions-v1','source_path':str(pred),'source_sha256':digest(pred),'reference_sha256':digest(root/'research/stage2_translation_adapter/artifacts/val_predictions.json'),'validated_pairs':len(a),'input_hash_mismatches':0,'fusion_pairs_per_flight':119,'semantics':'raw older-body-frame displacement in metres; no bias or covariance correction'}
   p=out/'compatible_predictions.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
  status('running',stage='score_'+name)
  run([sys.executable,base/'score_and_calibrate.py','--model','full_epoch74','--split',name,'--predictions',pred,'--records',rec,'--out',out])
  status('running',stage='completed_'+name)
 status('complete',checkpoint_sha256=sha,original24_predictions_sha256=digest(out/'original24_predictions.json'),cal24_predictions_sha256=digest(out/'cal24_predictions.json'))
except BaseException as e:
 traceback.print_exc();status('failed',error=repr(e));raise
