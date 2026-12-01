#!/usr/bin/env python3
import json
from pathlib import Path
H=Path(__file__).resolve().parent; A=H/'artifacts'
model=json.loads((A/'fusion_status.json').read_text()); out={'status':'complete','scope':'local same-pair GT displacement backend controls; not model predictions or deployment inputs','oracle_label_artifact':str(A/'local_oracle/gt_k10_labels.json'),'flight_ids':[], 'sigma_results':{},'model_fusion_sigma_0p35':{}}
gt=json.loads((A/'local_oracle/gt_k10_labels.json').read_text()); out['flight_ids']=gt['flight_ids']; out['oracle_artifact_sha256']=__import__('hashlib').sha256(Path(out['oracle_label_artifact']).read_bytes()).hexdigest()
for eid in out['flight_ids']:
 m0=model['arms'][f'{eid}/same_policy_no_measurement']['ate_full_m']; mm=model['arms'][f'{eid}/cached_translation']['ate_full_m']
 out['model_fusion_sigma_0p35'][eid]={'same_policy_no_measurement_ate_m':m0,'learned_prediction_ate_m':mm,'learned_delta_m':mm-m0}
for tag,sigma in [('sigma_0p35',0.35),('sigma_0p02',0.02)]:
 d=json.loads((A/'local_oracle'/tag/'fusion_status.json').read_text()); q={}
 ids=sorted({k.split('/')[0] for k,v in d['arms'].items() if isinstance(v,dict) and k.endswith('/oracle_translation')})
 if ids!=out['flight_ids']: raise RuntimeError(f'{tag}: oracle flight IDs mismatch')
 for eid in ids:
  c=d['arms'][f'{eid}/same_policy_no_measurement']['ate_full_m']; z=d['arms'][f'{eid}/oracle_translation']['ate_full_m']
  same=d['arms'][f'{eid}/same_policy_no_measurement']['event_pairs']==d['arms'][f'{eid}/oracle_translation']['event_pairs']
  if not same or d['arms'][f'{eid}/oracle_translation']['events']!=119 or d['arms'][f'{eid}/same_policy_no_measurement']['events']!=119 or d['arms'][f'{eid}/oracle_translation']['skips']: raise RuntimeError(f'{tag}/{eid}: exact-pair gate failed')
  q[eid]={'same_policy_no_measurement_ate_m':c,'oracle_gt_ate_m':z,'oracle_delta_m':z-c,'same_pair_events_control':same,
          'events':d['arms'][f'{eid}/oracle_translation']['events'],'skips':len(d['arms'][f'{eid}/oracle_translation']['skips'])}
 out['sigma_results'][tag]={'sigma_m':sigma,'flight_results':q,'mean_ate_control_m':sum(v['same_policy_no_measurement_ate_m'] for v in q.values())/len(q),'mean_ate_oracle_m':sum(v['oracle_gt_ate_m'] for v in q.values())/len(q),'mean_oracle_delta_m':sum(v['oracle_delta_m'] for v in q.values())/len(q)}
p=A/'local_oracle/oracle_control_summary.json';p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); print(json.dumps(out,indent=2))
