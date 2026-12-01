#!/usr/bin/env python3
"""Start or resume the isolated intermediate run in a detached session."""
import json, os, subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
S=H/'launcher_status.json'
if S.exists():
    try:
        old=json.loads(S.read_text()); pid=int(old.get('pid',0))
        os.kill(pid,0)
        raise SystemExit(f"already active (launcher pid {pid}, status={old.get('status')})")
    except ProcessLookupError: pass
    except (ValueError,TypeError): pass
log=(H/'launcher.log').open('ab',buffering=0)
p=subprocess.Popen(['/data/backups/rganapa/Sebastian/venv-teacher/bin/python',str(H/'run_intermediate.py')],cwd=H,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'launched':True,'pid':p.pid,'log':str(H/'launcher.log'),'status':str(S)}))
