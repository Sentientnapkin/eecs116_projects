#!/usr/bin/env python3
"""Evaluate one finished model on frozen original24 + CAL24, then fixed local fusion."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(cmd,env,log):
 Path(log).parent.mkdir(parents=True,exist_ok=True)
 with open(log,'w') as f: subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=7200)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True,choices=['512','full']);ap.add_argument('--config',default=str(HERE/'evaluation_config.json'));a=ap.parse_args()
 cfg=json.loads(Path(a.config).read_text());spec=cfg['models'][a.model]; resolve=lambda k:(ROOT/spec[k]).resolve(); status=resolve('training_status'); ckpath=resolve('checkpoint'); dataroot=resolve('data_root'); manifest=resolve('data_manifest'); source=resolve('model_source_root')
 st=json.loads(status.read_text())
 if st.get('status')!='training_complete' or int(st.get('epoch_completed',0))!=200:raise RuntimeError(f'{a.model}: training not complete at epoch 200')
 expected_sha=st.get('best_checkpoint_sha256')
 if not expected_sha:raise RuntimeError(f'{a.model}: final best checkpoint hash absent')
 blob=ckpath.read_bytes(); actual=hashlib.sha256(blob).hexdigest()
 if actual!=expected_sha:raise RuntimeError(f'{a.model}: best checkpoint differs from completed training receipt')
 cap=subprocess.run([str(ROOT/'research/stage1_20261128/storage/capacity_gate.py'),'check'],capture_output=True,text=True,timeout=30)
 if cap.returncode:raise RuntimeError('600GB capacity gate failed: '+cap.stdout[-300:]+cap.stderr[-300:])
 out=HERE/'artifacts'/a.model;out.mkdir(parents=True,exist_ok=True)
 # Immutable content-addressed byte snapshot pins the best checkpoint used for all runs.
 pinned=out/f'checkpoint_best_{actual[:16]}.pt'
 if pinned.exists() and sha(pinned)!=actual:raise RuntimeError('pinned checkpoint snapshot collision')
 if not pinned.exists():
  tmp=pinned.with_suffix('.tmp');tmp.write_bytes(blob);os.replace(tmp,pinned)
 py=Path(cfg['python']);threads=min(2,int(cfg['watch']['max_cpu_threads']));batch=int(cfg['watch']['prediction_batch_size'])
 env=os.environ.copy();env.update(OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS=str(threads),NUMEXPR_NUM_THREADS=str(threads),CUDA_VISIBLE_DEVICES='')
 recordsdir=out/'records'
 run([str(py),str(HERE/'prepare_records.py'),'--model',a.model,'--data-manifest',str(manifest),'--data-root',str(dataroot),'--out-dir',str(recordsdir)],env,out/'prepare_records.log')
 receipt=json.loads((recordsdir/'records_receipt.json').read_text());
 for split,file,expected_ids,outfile in [('original24','original24_records.json','original24_ids.json','original24_predictions.json'),('cal24','cal24_records.json','cal24_ids.json','cal24_predictions.json')]:
  recs=json.loads((recordsdir/file).read_text()); ids=sorted(r['id'] for r in recs); (recordsdir/expected_ids).write_text(json.dumps(ids,indent=2)+'\n')
  run([str(py),str(HERE/'predict_model.py'),'--model',a.model,'--model-source-root',str(source),'--checkpoint',str(pinned),'--expected-sha256',actual,'--records',str(recordsdir/file),'--expected-ids',str(recordsdir/expected_ids),'--split',('frozen-24-VAL' if split=='original24' else 'CAL24'),'--out',str(out/outfile),'--batch-size',str(batch),'--threads',str(threads)],env,out/f'predict_{split}.log')
  run([str(py),str(HERE/'score_and_calibrate.py'),'--model',a.model,'--split',split,'--predictions',str(out/outfile),'--records',str(recordsdir/file),'--out',str(out)],env,out/f'score_{split}.log')
 # Full-frame hash parity ensures every model saw the exact original 96-model causal endpoints.
 reference=json.loads((ROOT/'research/stage2_translation_adapter/artifacts/val_predictions.json').read_text())
 current=json.loads((out/'original24_predictions.json').read_text())
 key=lambda r:(r['flight_id'],tuple(r['raw_indices']),int(r['horizon_frames']))
 refmap={key(r):r for r in reference['rows']}; curmap={key(r):r for r in current['rows']}
 if len(refmap)!=len(reference['rows']) or curmap.keys()!=refmap.keys():raise RuntimeError(f'{a.model}: original24 frame-pair key coverage differs from 96 reference')
 mismatches=[k for k,r in curmap.items() if r['input_sha256']!=refmap[k]['input_sha256'] or r['frame_pair']!=refmap[k]['frame_pair'] or r['timestamps_s']!=refmap[k]['timestamps_s']]
 if mismatches:raise RuntimeError(f'{a.model}: causal input hash mismatch for {len(mismatches)} frame pairs')
 # Raw prediction output only; fixed heuristic sigma and same update schedule as the 96-model arm.
 fusionstatus=out/'fusion'/'fusion_status.json';fusionroot=out/'fusion'/'builds'
 compatible=out/'fusion'/'compatible_predictions.json'
 run([str(py),str(HERE/'convert_for_fusion.py'),'--predictions',str(out/'original24_predictions.json'),'--checkpoint-status',str(status),'--output',str(compatible)],env,out/'fusion_conversion.log')
 run([str(py),str(ROOT/'research/stage2_translation_adapter/fusion_harness.py'),'--predictions',str(compatible),'--checkpoint-status',str(status),'--allow-external-predictions','--model-name',a.model,'--sigma',str(cfg['watch']['fixed_fusion_sigma_m']),'--output-root',str(fusionroot),'--status-output',str(fusionstatus)],env,out/'fusion.log')
 fs=json.loads(fusionstatus.read_text());
 if fs.get('status')!='complete' or fs.get('covariance_sigma_m')!=cfg['watch']['fixed_fusion_sigma_m']:raise RuntimeError(f'{a.model}: local fusion status/sigma incorrect')
 baseline=json.loads((ROOT/'research/stage2_translation_adapter/artifacts/fusion_status.json').read_text())
 for eid in baseline['flight_ids'] if 'flight_ids' in baseline else sorted({k.split('/')[0] for k in baseline['arms'] if isinstance(baseline['arms'][k],dict) and k.endswith('/cached_translation')}):
  m=fs['arms']; expected=[(k,k-10) for k in range(10,1200,10)]
  for arm in ('same_policy_no_measurement','cached_translation'):
   row=m.get(f'{eid}/{arm}')
   if not row or row['status']!='complete' or row['event_pairs']!=[[x,y] for x,y in expected] or row['skips'] or row['events']!=119:raise RuntimeError(f'{a.model}/{eid}/{arm}: exact fixed fusion gate failed')
  if m[f'{eid}/same_policy_no_measurement']['event_pairs']!=m[f'{eid}/cached_translation']['event_pairs']:raise RuntimeError(f'{a.model}/{eid}: model/control event pair mismatch')
  if m[f'{eid}/same_policy_no_measurement']['ate_full_m']!=baseline['arms'][f'{eid}/same_policy_no_measurement']['ate_full_m']:raise RuntimeError(f'{a.model}/{eid}: same-policy control diverges from 96 baseline')
  if m[f'{eid}/cached_translation']['event_pairs']!=baseline['arms'][f'{eid}/cached_translation']['event_pairs']:raise RuntimeError(f'{a.model}/{eid}: event schedule differs from 96 run')
 outbytes=sum(p.stat().st_size for p in out.rglob('*') if p.is_file() and not p.is_symlink())
 namespace_bytes=sum(p.stat().st_size for p in (HERE/'artifacts').rglob('*') if p.is_file() and not p.is_symlink())
 if outbytes>cfg['watch']['max_artifact_bytes'] or namespace_bytes>cfg['watch']['max_artifact_bytes']:raise RuntimeError(f'{a.model}: evaluation artifacts exceeded 1GB cap: model={outbytes} namespace={namespace_bytes}')
 receipt.update({'model':a.model,'checkpoint_sha256':actual,'pinned_checkpoint':str(pinned),'original24_prediction_sha256':sha(out/'original24_predictions.json'),'cal24_prediction_sha256':sha(out/'cal24_predictions.json'),'original24_metrics_sha256':sha(out/'original24_metrics.json'),'cal24_calibration_sha256':sha(out/'cal24_calibration.json'),'causal_input_hash_parity_96':{'matched_pairs':len(curmap),'mismatches':0},'fusion_status_sha256':sha(fusionstatus),'fusion_sigma_m':cfg['watch']['fixed_fusion_sigma_m'],'fusion_covariance_or_bias_correction_applied':False,'artifact_bytes':outbytes,'evaluation_namespace_bytes':namespace_bytes,'capacity_gate':cap.stdout.strip(),'complete':True,'test745_opened':False})
 (out/'evaluation_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps({'model':a.model,'status':'complete','checkpoint_sha256':actual,'prediction_rows':current['row_count'],'input_hash_parity_pairs':len(curmap),'fusion_flights':fs['completed_flights'],'artifact_bytes':outbytes},indent=2))
if __name__=='__main__':main()
