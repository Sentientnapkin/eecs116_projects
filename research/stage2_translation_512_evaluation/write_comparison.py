#!/usr/bin/env python3
"""One-factor report comparing immutable size-specific outputs to 96-model baseline."""
import json,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[1]
def main():
 base=json.load(open(ROOT/'research/measurement_calibration_round2/results.json'))
 oldfusion=json.load(open(ROOT/'research/stage2_translation_adapter/artifacts/fusion_status.json'))
 report={'schema':'stage2-model-scale-comparison-v1','scope':'same frozen original24 evaluation, same frozen CAL24 fit split, raw predictions, fixed sigma 0.35 local fusion','models':{'96':{'training_examples':96,'checkpoint_sha256':base['checkpoint_sha256'],'original24_k10_raw':base['original24_fixed_eval']['raw'],'cal24_calibration':base['cal24'],'fusion':{}}},'training_example_counts':{'96':96,'512':512,'full':9682},'no_calibration_correction_in_fusion':True,'test745_opened':False}
 for k,v in oldfusion['arms'].items():
  if isinstance(v,dict) and k.endswith('/same_policy_no_measurement'):
   eid=k.split('/')[0]; learned=oldfusion['arms'][f'{eid}/cached_translation']
   report['models']['96']['fusion'][eid]={'same_policy_control_ate_m':v['ate_full_m'],'cached_translation_ate_m':learned['ate_full_m'],'delta_m':learned['ate_full_m']-v['ate_full_m'],'events':learned['events'],'skips':len(learned['skips'])}
 for name in ('512','full'):
  d=H/'artifacts'/name
  if not (d/'evaluation_receipt.json').is_file():continue
  rec=json.load(open(d/'evaluation_receipt.json')); met=json.load(open(d/'original24_metrics.json'));cal=json.load(open(d/'cal24_calibration.json'));f=json.load(open(d/'fusion/fusion_status.json'))
  report['models'][name]={'training_examples':report['training_example_counts'][name],'checkpoint_sha256':rec['checkpoint_sha256'],'original24_prediction_sha256':rec['original24_prediction_sha256'],'original24_k10':met['metrics']['K10'],'cal24_calibration':cal,'fusion':{}}
  for k,v in f['arms'].items():
   if isinstance(v,dict) and k.endswith('/same_policy_no_measurement'):
    eid=k.split('/')[0];learned=f['arms'][f'{eid}/cached_translation']
    report['models'][name]['fusion'][eid]={'same_policy_control_ate_m':v['ate_full_m'],'cached_translation_ate_m':learned['ate_full_m'],'delta_m':learned['ate_full_m']-v['ate_full_m'],'events':learned['events'],'skips':len(learned['skips'])}
 if '512' in report['models']:
  old=report['models']['96']['original24_k10_raw'];new=report['models']['512']['original24_k10']
  report['matched_original24_k10_raw_comparison']={'pairs':old['pairs'],'96':{'mean_endpoint_error_m':old['mean_endpoint_error_m'],'median_endpoint_error_m':old['median_endpoint_error_m'],'rmse_vector_m':old['rmse_vector_m']},'512':{'mean_endpoint_error_m':new['pooled_mean_error_norm_m'],'median_endpoint_error_m':new['pooled_median_error_norm_m'],'rmse_vector_m':sum(x*x for x in new['pooled_axis_rmse_m'])**0.5},'mean_endpoint_error_delta_m_512_minus_96':new['pooled_mean_error_norm_m']-old['mean_endpoint_error_m']}
 p=H/'artifacts'/'cross_model_comparison.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({'output':str(p),'models':list(report['models'])},indent=2))
if __name__=='__main__':main()
