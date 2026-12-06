#!/usr/bin/env python3
"""Bounded causal frontend/window pilot on three existing public VAL flights."""
import os, sys, json, time, hashlib, shutil
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); HERE=Path(__file__).resolve().parent
S=Path('/data/backups/rganapa/Sebastian'); FIX=ROOT/'research/stage2_translation_full/high_compute_audit/relative_translation_oracle/fixed_schedule'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(FIX))
import run_fixed_schedule as fix
from research.single_model import run_variant as rv
from research import wasm_eval as w
from viobench.tools.runner.metrics import evaluate_trajectory
import numpy as np
os.environ.update(VIOBENCH_SRC='/dev/shm/sebastian-vio/viobench',VIOBENCH_PNG_CACHE='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH='/dev/shm/sebastian-vio/viobench')
# Existing frozen three-scene panel, selected before seeing the current runs.
ids=['s3v3va-fo-9300457','s3v3va-ro-9300005','s3v3va-wa-9300305']
pool=HERE/'pool';pool.mkdir(exist_ok=True)
for eid in ids:
 p=pool/(eid+'.zip')
 if not p.exists():p.symlink_to(Path(fix.ARCHIVES[eid]).resolve())
# Same startup prior, IMU integration, edge setting, cadence, and code. No oracle updates.
base=fix.ARMS['fixed_no_rt']
wide=' GRID_X=16 GRID_Y=12 MAX_CLONES=14 MAX_OBS=16 MAX_UPDATE_FEATURES=60'
def replace(flags,key,value): return ' '.join(x for x in flags.split() if not x.startswith(key+'='))+' '+key+'='+str(value)
classical=replace(base,'LC_ENABLE',0)
# Extra defines are removed before append, so no conflicting command-line macros.
def expand(flags):
 for k in ['GRID_X','GRID_Y','MAX_CLONES','MAX_OBS','MAX_UPDATE_FEATURES']:
  flags=' '.join(x for x in flags.split() if not x.startswith(k+'='))
 return flags+wide
arms={'current_control':base,'classical_control':classical,'classical_wide':expand(classical),'learned_wide':expand(base)}
fix.HERE=HERE;fix.SOURCE=FIX/'source_fixed_schedule.c';shutil.copyfile(FIX/'CMakeLists.template',HERE/'CMakeLists.template')
status={'status':'running','ids':ids,'scope':'public VAL only, strict past/current inputs, no oracle, no test/server, no production edits','description':'320x240; 10-frame clone interval; controls 10x6 tracks and 8 clones; wide 16x12 tracks and 14 clones; backend remains iterated MSCKF, not BA; LC_ENABLE=0 disables learned anchor; same startup prior and edge settings','arms':{}}
def save():
 t=HERE/'status.tmp';t.write_text(json.dumps(status,indent=2,allow_nan=False)+'\n');t.replace(HERE/'status.json')
save()
try:
 for name,flags in arms.items():
  start=time.monotonic();build=fix.build(name,flags); build_s=time.monotonic()-start
  start=time.monotonic();score=rv.run_guest_fast(Path(build['wasm_path']),pool,HERE/'runs',workers=1,name=name);wall=time.monotonic()-start
  rows=json.loads(score.read_text())['rows'];out=[]
  for row in rows:
   if not row.get('completed') or row.get('failure') or row.get('filled_full') or row.get('ate_full') is None:raise RuntimeError(str(row))
   e=w.read_episode(pool/(row['episode']+'.zip'),frames='none'); log=next((score.parent/row['episode']/'report/logs').glob('*/estimate.tum')); est=w.load_estimates(log,e.frame_times); gt=e.ground_truth_state()
   # Position increment RMSE in the common camera-0 coordinates; 10-frame/0.5s horizon.
   err=(est[10:,:3]-est[:-10,:3])-(gt[10:,:3]-gt[:-10,:3]);init=est[:100,:3]-gt[:100,:3]
   row['world_increment_error_0p5s_m']=float(np.sqrt(np.mean(np.sum(err**2,axis=1))))
   m=evaluate_trajectory(gt,est,e.frame_times,delta_seconds=.5)
   row['rpe_translation_0p5s_m']=m.rpe_translation_rmse;row['rpe_rotation_0p5s_rad']=m.rpe_rotation_rmse
   row['ate_first_5s_m']=float(np.sqrt(np.mean(np.sum(init**2,axis=1))))
   out.append(row)
  status['arms'][name]={'flags':flags,'build':build,'build_wall_s':build_s,'evaluation_wall_s_all_3':wall,'wall_s_per_frame_including_decode_and_scoring':wall/3600,'scores_path':str(score),'rows':out,'means':{k:float(np.mean([r[k] for r in out])) for k in ['ate_full','ate_first_5s_m','rpe_translation_0p5s_m','peak_fuel_per_frame']}}
  save()
 status['status']='complete';save()
except BaseException as ex:
 status['status']='failed';status['error']=repr(ex);save();raise
