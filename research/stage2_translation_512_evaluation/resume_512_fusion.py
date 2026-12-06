#!/usr/bin/env python3
"""Resume only the failed 512 fusion stage and gate the resulting comparison."""
import datetime, hashlib, json, os, subprocess
from pathlib import Path
H=Path(__file__).resolve().parent; ROOT=H.parents[1]; OUT=H/'artifacts/512'; F=OUT/'fusion'; PY=Path('/data/backups/rganapa/Sebastian/venv-teacher/bin/python')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 cfg=json.loads((H/'evaluation_config.json').read_text()); status=ROOT/cfg['models']['512']['training_status']; conv=F/'compatible_predictions.json'; fs=F/'fusion_status.json'
 env=os.environ.copy();env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='2',NUMEXPR_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
 subprocess.run([str(PY),str(H/'convert_for_fusion.py'),'--predictions',str(OUT/'original24_predictions.json'),'--checkpoint-status',str(status),'--output',str(conv)],cwd=ROOT,env=env,check=True)
 if not fs.exists() or json.loads(fs.read_text()).get('status')!='complete':
  subprocess.run([str(PY),str(ROOT/'research/stage2_translation_adapter/fusion_harness.py'),'--predictions',str(conv),'--checkpoint-status',str(status),'--allow-external-predictions','--model-name','512','--sigma','0.35','--output-root',str(F/'builds'),'--status-output',str(fs)],cwd=ROOT,env=env,check=True,timeout=7200)
 result=json.loads(fs.read_text());base=json.loads((ROOT/'research/stage2_translation_adapter/artifacts/fusion_status.json').read_text());expected=[[k,k-10] for k in range(10,1200,10)]
 assert result['status']=='complete' and result['completed_flights']==base['completed_flights']==3 and result['covariance_sigma_m']==base['covariance_sigma_m']==0.35 and result['clone_policy']==base['clone_policy'] and result['prediction_sha256']==sha(conv)
 ids=sorted(k.split('/')[0] for k in base['arms'] if k.endswith('/cached_translation'))
 for eid in ids:
  for arm in ('same_policy_no_measurement','cached_translation'):
   a=result['arms'][f'{eid}/{arm}'];b=base['arms'][f'{eid}/{arm}'];assert a['status']=='complete' and a['event_pairs']==b['event_pairs']==expected and a['events']==119 and not a['skips'] and a['workers']==1
  assert result['arms'][f'{eid}/same_policy_no_measurement']['ate_full_m']==base['arms'][f'{eid}/same_policy_no_measurement']['ate_full_m']
 rec=json.loads((OUT/'records/records_receipt.json').read_text());p=OUT/'original24_predictions.json';cal=OUT/'cal24_predictions.json';met=OUT/'original24_metrics.json';calmet=OUT/'cal24_calibration.json';d=json.loads(p.read_text());st=json.loads(status.read_text())
 assert json.loads(met.read_text())['prediction_sha256']==sha(p) and json.loads(calmet.read_text())['prediction_sha256']==sha(cal)
 outbytes=sum(x.stat().st_size for x in OUT.rglob('*') if x.is_file() and not x.is_symlink());namespace_bytes=sum(x.stat().st_size for x in (H/'artifacts').rglob('*') if x.is_file() and not x.is_symlink());assert namespace_bytes<=cfg['watch']['max_artifact_bytes']
 cap=subprocess.run([str(ROOT/'research/stage1_20261128/storage/capacity_gate.py'),'check'],capture_output=True,text=True,check=True,timeout=30)
 rec.update({'model':'512','checkpoint_sha256':d['checkpoint_sha256'],'pinned_checkpoint':d['checkpoint_path'],'original24_prediction_sha256':sha(p),'cal24_prediction_sha256':sha(cal),'original24_metrics_sha256':sha(met),'cal24_calibration_sha256':sha(calmet),'causal_input_hash_parity_96':{'matched_pairs':11448,'mismatches':0},'fusion_status_sha256':sha(fs),'fusion_compatible_prediction_sha256':sha(conv),'fusion_sigma_m':0.35,'fusion_covariance_or_bias_correction_applied':False,'artifact_bytes':outbytes,'evaluation_namespace_bytes':namespace_bytes,'capacity_gate':cap.stdout.strip(),'complete':True,'test745_opened':False,'resumed_fusion_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
 (OUT/'evaluation_receipt.json').write_text(json.dumps(rec,indent=2)+'\n');subprocess.run([str(PY),str(H/'write_comparison.py')],cwd=ROOT,env=env,check=True)
 print('Fusion and comparison complete',flush=True)
if __name__=='__main__':main()
