#!/usr/bin/env bash
set -euo pipefail
ROOT="/data/backups/rganapa/Sebastian/eecs116_projects"
PY="/data/backups/rganapa/Sebastian/venv-teacher/bin/python"
HERE="$ROOT/research/stage2_translation_adapter"
CK="$ROOT/research/stage2_translation_intermediate/artifacts/checkpoint_best.pt"
TRAIN_STATUS="$ROOT/research/stage2_translation_intermediate/artifacts/training_status.json"
STATUS="$HERE/artifacts/watcher_status.json"
mkdir -p "$HERE/artifacts"
PHASE="starting"
finish_status() { rc=$?; if [[ $rc -ne 0 ]]; then "$PY" - "$STATUS" "$PHASE" "$rc" <<'PYFAIL'
import datetime,json,sys
p,phase,code=sys.argv[1:]; json.dump({"status":"failed","phase":phase,"exit_code":int(code),"failed_utc":datetime.datetime.now(datetime.timezone.utc).isoformat()},open(p,"w"),indent=2);open(p,"a").write("\n")
PYFAIL
fi; }
trap finish_status EXIT
PHASE="waiting_for_training_complete"
printf '{"status":"waiting_for_training_complete","checkpoint":"%s","started_utc":"%s"}\n' "$CK" "$(date -u +%FT%TZ)" > "$STATUS"
for attempt in $(seq 1 360); do
  if [[ -s "$CK" && -s "$TRAIN_STATUS" ]] && "$PY" - "$TRAIN_STATUS" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))
raise SystemExit(0 if s.get('status')=='training_complete' and int(s.get('epoch_completed',0))==200 else 1)
PY
  then
    PHASE="exporting_final_best"
    expected_sha=$("$PY" - "$TRAIN_STATUS" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))['best_checkpoint_sha256'])
PY
)
    printf '{"status":"exporting_final_best","checkpoint":"%s","expected_checkpoint_sha256":"%s","started_utc":"%s"}\n' "$CK" "$expected_sha" "$(date -u +%FT%TZ)" > "$STATUS"
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$PY" "$HERE/predict_val.py" --checkpoint "$CK" --expected-checkpoint-sha256 "$expected_sha" --data-root "$ROOT/research/stage2_translation_intermediate" --out "$HERE/artifacts/val_predictions.json" --batch-size 24 > "$HERE/artifacts/predict.log" 2>&1
    "$PY" - "$HERE/artifacts/val_predictions.json" "$STATUS" <<'PY'
import hashlib,json,sys
p,s=sys.argv[1:]
d=json.load(open(p)); out={'status':'complete','finished_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'output':p,'output_sha256':hashlib.sha256(open(p,'rb').read()).hexdigest(),'checkpoint_sha256':d['checkpoint_sha256'],'row_count':d['row_count'],'skipped_rows':len(d.get('skipped_rows',[]))}
json.dump(out,open(s,'w'),indent=2);open(s,'a').write('\n')
PY
    PHASE="complete"
    exit 0
  fi
  sleep 60
done
printf '{"status":"timeout_waiting_for_training_complete","checkpoint":"%s","finished_utc":"%s"}\n' "$CK" "$(date -u +%FT%TZ)" > "$STATUS"
exit 2
