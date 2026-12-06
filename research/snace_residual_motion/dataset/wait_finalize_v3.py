#!/usr/bin/env python3
"""Wait for both bounded export queues; finalize only after both succeeded."""
import json, os, subprocess, sys, time
from pathlib import Path
H=Path(__file__).resolve().parent

def status(result):
    tmp=H/'v3_finalize_status.tmp.json'
    tmp.write_text(json.dumps(result)+'\n')
    os.replace(tmp, H/'v3_finalize_status.json')

status({'status':'running','exit_code':None,'pid':os.getpid()})
try:
    while True:
        files=[H/'v3_val90_status.json', H/'v3_train384_status.json']
        if all(p.exists() for p in files):
            states=[json.loads(p.read_text()) for p in files]
            if any(s.get('exit_code') is not None and s['exit_code'] != 0 for s in states):
                raise RuntimeError(f'export failed: {states}')
            if all(s.get('exit_code') == 0 for s in states):
                subprocess.run([sys.executable, str(H/'finalize_v3.py')], check=True)
                result={'status':'complete','exit_code':0}
                break
        time.sleep(20)
except Exception as e:
    result={'status':'failed','exit_code':1,'error':str(e)}
status(result)
print(json.dumps(result),flush=True)
sys.exit(result['exit_code'])
