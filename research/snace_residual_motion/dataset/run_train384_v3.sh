#!/usr/bin/env bash
set -u
cd "$(dirname "$0")" || exit 1
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
exec 9>v3_train384_job.lock
if ! flock -n 9; then
  echo 'A train384 job is already running.' >&2
  exit 1
fi
write_status() {
  "$PY" - "$1" "${2:-}" "$$" <<'PY'
import json, os, sys, time
from pathlib import Path
p = Path('v3_train384_status.json'); tmp = p.with_name(p.name + '.tmp')
tmp.write_text(json.dumps({'status':sys.argv[1], 'exit_code':int(sys.argv[2]) if sys.argv[2] else None, 'pid':int(sys.argv[3]), 'updated_unix':time.time()}, indent=2) + '\n')
os.replace(tmp, p)
PY
}
if ! "$PY" -c "import json; assert json.load(open('v3_five_integrity.json'))['pass']; assert 'Parity check PASSED.' in open('parity_v3.log').read()"; then
  write_status gate_failed 1
  exit 1
fi
write_status running
"$PY" -u export_v3_queue.py --split train --workers 4
rc=$?
if [ "$rc" -eq 0 ]; then write_status complete "$rc"; else write_status failed "$rc"; fi
exit "$rc"
