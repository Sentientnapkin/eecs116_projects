#!/usr/bin/env python3
"""Re-score saved poses with benchmark SE(3) RPE and explicit startup ATE."""
import json,sys,numpy as np
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects');HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));from research import wasm_eval as w
from viobench.tools.runner.metrics import evaluate_trajectory
s=json.loads((HERE/'status.json').read_text()); out={'status':s['status'],'note':'SE(3) RPE with benchmark convention, 0.5s; startup is first 100 frames; wall time includes WASM decoding and harness; native runtime not measured','arms':{}}
for name,a in s['arms'].items():
 rows=[]
 for row in a['rows']:
  eid=row['episode'];ep=w.read_episode(HERE/'pool'/(eid+'.zip'),frames='none');score=Path(a['scores_path']);est=w.load_estimates(next((score.parent/eid/'report/logs').glob('*/estimate.tum')),ep.frame_times);truth=ep.ground_truth_state();m=evaluate_trajectory(truth,est,ep.frame_times,delta_seconds=.5)
  rows.append({'id':eid,'ate_m':row['ate_full'],'ate_first_5s_m':row['ate_first_5s_m'],'rpe_translation_0p5s_m':m.rpe_translation_rmse,'rpe_rotation_0p5s_rad':m.rpe_rotation_rmse,'peak_fuel':row['peak_fuel_per_frame']})
 keys=['ate_m','ate_first_5s_m','rpe_translation_0p5s_m','rpe_rotation_0p5s_rad']
 out['arms'][name]={'rows':rows,'mean':{k:float(np.mean([r[k] for r in rows])) for k in keys},'peak_fuel':max(r['peak_fuel'] for r in rows),'wall_s_per_frame_with_harness':(json.loads((HERE/'status_superseded_sn0_larger_net.json').read_text())['arms']['current_control']['wall_s_per_frame_including_decode_and_scoring'] if name=='current_control' else a['wall_s_per_frame_including_decode_and_scoring'])}
(HERE/'report.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
