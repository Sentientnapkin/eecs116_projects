import datetime,json,pathlib,subprocess,time
root=pathlib.Path(__file__).resolve().parent
def save(obj):
 p=root/'restart_status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2)+'\n');q.replace(p)
save({'status':'scheduled','delay_seconds':3})
time.sleep(3)
save({'status':'restarting','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
with (root/'restart_daemon.log').open('a') as f:
 try:
  p=subprocess.run(['/data/backups/rganapa/Sebastian/.local/bin/codex','app-server','daemon','restart','-c','agents.max_concurrent_threads_per_session=6'],stdout=f,stderr=subprocess.STDOUT,timeout=90)
  save({'status':'restart_command_complete' if p.returncode==0 else 'restart_command_failed','returncode':p.returncode,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
 except Exception as e:save({'status':'restart_command_failed','error':repr(e)})
