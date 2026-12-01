#!/usr/bin/env python3
"""Run bounded full-map local rendering, then the 24-label corrected-depth screen."""
import os,json,subprocess,time
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); OUT=ROOT/'research/stage1_20261128/depth_validation'; ST=ROOT/'research/stage1_20261128'; PY_SIM='/data/backups/rganapa/Sebastian/venv-sim11/bin/python'; PY_TEACHER='/data/backups/rganapa/Sebastian/venv-teacher/bin/python'; STATUS=OUT/'pipeline_status.json'
def atomic(d):
 p=STATUS.with_suffix('.json.tmp');p.write_text(json.dumps(d,indent=2)+'\n');p.replace(STATUS)
def main():
 d={'status':'preflight','started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'render_script':str(OUT/'render_24.py'),'screen_script':str(OUT/'run_24_screen.py'),'depth_map_source':str(ST/'depth/out'),'input_zip_source':'/data/backups/rganapa/Sebastian/gen3/out/keep','downloads':False,'max_renderer_workers':1,'max_evaluator_workers':1};atomic(d)
 gate=subprocess.run([PY_TEACHER,str(ST/'storage/capacity_gate.py'),'check'],capture_output=True,text=True)
 if gate.returncode: raise RuntimeError('capacity gate failed '+gate.stdout+gate.stderr)
 d['capacity_gate']=gate.stdout.strip();d['status']='rendering';atomic(d)
 with (OUT/'run.log').open('ab') as log:
  p=subprocess.run([PY_SIM,'-u',str(OUT/'render_24.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
 if p.returncode: raise RuntimeError('render phase failed with '+str(p.returncode))
 d['status']='screening';d['render_status']=str(OUT/'render_status.json');atomic(d)
 with (OUT/'run.log').open('ab') as log:
  p=subprocess.run([PY_TEACHER,'-u',str(OUT/'run_24_screen.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
 if p.returncode: raise RuntimeError('24-label estimator screen failed with '+str(p.returncode))
 d['status']='complete';d['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());d['screen_status']=str(OUT/'status.json');atomic(d)
if __name__=='__main__':main()
