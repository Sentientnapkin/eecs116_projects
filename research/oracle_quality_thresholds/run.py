#!/usr/bin/env python3
"""Resumable fixed-schedule noisy-oracle VAL sweep; no inference or TEST."""
import argparse,fcntl,hashlib,importlib.util,json,os,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
H=Path(__file__).resolve().parent; ROOT=H.parents[1]; B=ROOT/'research/high_accuracy_oracle_bundle'; FIX=ROOT/'research/stage2_translation_full/high_compute_audit/relative_translation_oracle/fixed_schedule'
spec=importlib.util.spec_from_file_location('bundle',B/'run.py'); bundle=importlib.util.module_from_spec(spec);spec.loader.exec_module(bundle)
sys.path.insert(0,str(FIX));import run_fixed_schedule as fix
fix.HERE=H;fix.SOURCE=H/'source.c'
base=fix.ARMS['fixed_tilt_perfect_rt']+' OR_SCALE=1'
rot=base+' OR_ROT_ON=1 OR_ROT_MODE=1 OR_ROT_AGE=10 OR_ROT_EV=10 OR_ROT_T0=10 OR_ROT=0.002 OR_ROT_NK=0'
def rad(d):return format(d*3.141592653589793/180,'.12g')
arms={}
for x in (0.002,0.005,0.01,0.02,0.05):arms[f'tilt_white_{x:g}']=base+f' Q_WHITE={x}'
for x in (0.005,0.01,0.02,0.05,0.1):arms[f'tilt_scale_{x:g}']=base+f' Q_SCALE={x}'
for x in (0.1,0.25,0.5,1,3,5):arms[f'tilt_direction_{x}deg']=base+f' Q_DIRECTION={rad(x)}'
for x in (0.1,0.5,1,2):arms[f'tilt_noise_{x:g}deg']=base+f' Q_TILT={rad(x)}'
for x in (0.1,0.2,0.3,0.5,1,2):arms[f'tilt_noise_{x:g}deg_rotation']=rot+f' Q_ROT={rad(x)}'
for x in (0.002,0.005,0.01,0.02):arms[f'tilt_white_{x:g}_rotation']=rot+f' Q_WHITE={x}'
def atomic(p,d): bundle.atomic(p,d)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cohort',choices=['screen','confirm'],default='screen');ap.add_argument('--arms',nargs='*',choices=arms,default=list(arms));args=ap.parse_args()
 lock=(H/'RUNNING').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 cp=subprocess.run(['/data/backups/rganapa/Sebastian/venv-teacher/bin/python',str(ROOT/'research/stage1_20261128/storage/capacity_gate.py'),'check'],capture_output=True,text=True,timeout=30,check=True)
 archive=sorted((bundle.STRONG/'pools'/args.cohort).glob('*.zip')); manifest=json.loads((bundle.STRONG/(args.cohort+'_manifest.json')).read_text())
 assert len(archive)==24 and {a.stem for a in archive}=={x['id'] for x in manifest}
 for arm in args.arms:
  print(time.ctime(),args.cohort,arm,flush=True)
  b=fix.build(arm,arms[arm]);wasm=b['wasm_path'];folder=H/'runs'/args.cohort/arm;folder.mkdir(parents=True,exist_ok=True);sp=folder/'scores.json'
  old=json.loads(sp.read_text()) if sp.exists() else {'build_sha256':b['wasm_sha256'],'rows':[]}
  if old['build_sha256']!=b['wasm_sha256']:raise RuntimeError('checkpoint build mismatch')
  lookup={r['episode']:r for r in old['rows'] if not r.get('error')}
  cache=H/'cache'/b['wasm_sha256'];cache.mkdir(parents=True,exist_ok=True);os.environ['XDG_CACHE_HOME']=str(cache);os.environ['VIOBENCH_COMPILE_LOCK']=str(cache/'compile.lock')
  if len(lookup)<24:
   with (folder/'warm.log').open('a') as f:subprocess.run([bundle.EVAL,'-c','from pathlib import Path; import sys; from viobench.tools.runner.engine import Engine; Engine().module(Path(sys.argv[1]).read_bytes())',wasm],env=os.environ,stdout=f,stderr=subprocess.STDOUT,timeout=900,check=True)
  with ThreadPoolExecutor(max_workers=4) as ex:
   futures={ex.submit(bundle.one,a,wasm,folder,arm):a for a in archive if a.stem not in lookup}
   for fut in as_completed(futures):
    a=futures[fut]
    try: lookup[a.stem]=fut.result()
    except Exception as e: lookup[a.stem]={'episode':a.stem,'error':repr(e)}
    atomic(sp,{'build_sha256':b['wasm_sha256'],'flags':arms[arm],'rows':list(lookup.values())})
    print(arm,len(lookup),lookup[a.stem].get('error','ok'),flush=True)
  if any('error' in x for x in lookup.values()):raise RuntimeError(f'{arm}: errors; resume to retry')
 print('complete',flush=True)
if __name__=='__main__':main()
