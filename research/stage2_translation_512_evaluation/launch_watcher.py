#!/usr/bin/env python3
"""Start one detached, bounded model-evaluation watcher."""
import json,os,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent; cfg=json.loads((HERE/'evaluation_config.json').read_text());py=cfg['python']; art=HERE/'artifacts'; art.mkdir(parents=True,exist_ok=True);pidfile=art/'watcher.pid';log=(art/'watcher.log').open('ab',buffering=0)
if pidfile.exists():
 try:
  pid=int(pidfile.read_text().strip()); os.kill(pid,0)
  cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  if 'watch_models.py' in cmd:
   print(json.dumps({'status':'already_running','pid':pid,'cmd':cmd}));raise SystemExit(0)
 except (ProcessLookupError,ValueError,FileNotFoundError): pass
proc=subprocess.Popen([py,str(HERE/'watch_models.py'),str(HERE/'evaluation_config.json')],cwd=HERE.parents[1],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
pidfile.write_text(str(proc.pid)+'\n');time.sleep(1)
rc=proc.poll()
if rc is not None: raise SystemExit(f'watcher exited immediately rc={rc}; inspect {art/"watcher.log"}')
print(json.dumps({'status':'started','pid':proc.pid,'start_new_session':True,'stdin':'DEVNULL','config':str(HERE/'evaluation_config.json'),'watcher_status':str(art/'watcher_status.json')}))
