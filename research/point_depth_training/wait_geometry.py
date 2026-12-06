#!/usr/bin/env python3
"""Wait for both bounded trainers then run exactly one geometry evaluation."""
import json,subprocess,sys,time
from pathlib import Path
p=Path(__file__).resolve().parent
while True:
 states=[]
 for folder in ('artifacts','artifacts_compact'):
  f=p/folder/'status.json'
  states.append(json.loads(f.read_text())['status'] if f.exists() else 'starting')
 if 'failed' in states or 'paused' in states:raise RuntimeError('training did not complete: '+str(states))
 if states==['complete','complete']:break
 time.sleep(15)
subprocess.run([sys.executable,str(p/'evaluate_geometry.py')],check=True,timeout=600)
