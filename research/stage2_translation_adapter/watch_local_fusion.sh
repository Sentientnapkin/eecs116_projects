#!/usr/bin/env bash
set -euo pipefail
ROOT="/data/backups/rganapa/Sebastian/eecs116_projects"
PY="/data/backups/rganapa/Sebastian/venv-teacher/bin/python"
HERE="$ROOT/research/stage2_translation_adapter"
TRAIN="$ROOT/research/stage2_translation_intermediate/artifacts/training_status.json"
PRED="$HERE/artifacts/val_predictions.json"
ADAPTER_STATUS="$HERE/artifacts/watcher_status.json"
STATUS="$HERE/artifacts/local_fusion_watcher_status.json"
mkdir -p "$HERE/artifacts"
PHASE="waiting_for_final_prediction_export"
fail_status() { rc=$?; if [[ $rc -ne 0 ]]; then "$PY" - "$STATUS" "$PHASE" "$rc" <<'PYFAIL'
import datetime,json,sys
p,phase,code=sys.argv[1:]; json.dump({'status':'failed','phase':phase,'exit_code':int(code),'failed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},open(p,'w'),indent=2);open(p,'a').write('\n')
PYFAIL
fi; }
trap fail_status EXIT
printf '{"status":"%s","started_utc":"%s"}\n' "$PHASE" "$(date -u +%FT%TZ)" > "$STATUS"
for attempt in $(seq 1 480); do
 if [[ -s "$PRED" && -s "$TRAIN" && -s "$ADAPTER_STATUS" ]] && "$PY" - "$PRED" "$TRAIN" "$ADAPTER_STATUS" <<'PY'
import json,sys
p,t,a=map(lambda x:json.load(open(x)),sys.argv[1:])
raise SystemExit(0 if a.get('status')=='complete' and t.get('status')=='training_complete' and t.get('epoch_completed')==200 and p.get('checkpoint_sha256')==t.get('best_checkpoint_sha256') else 1)
PY
 then
   PHASE="running_one_worker_local_filter_diagnostic"
   printf '{"status":"%s","started_utc":"%s"}\n' "$PHASE" "$(date -u +%FT%TZ)" > "$STATUS"
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" "$HERE/fusion_harness.py" --predictions "$PRED" > "$HERE/artifacts/local_fusion.log" 2>&1
   "$PY" - "$HERE/artifacts/fusion_status.json" "$STATUS" <<'PY'
import json,sys
x=json.load(open(sys.argv[1])); x['status']='complete'; json.dump(x,open(sys.argv[2],'w'),indent=2);open(sys.argv[2],'a').write('\n')
PY
   PHASE="complete"
   exit 0
 fi
 sleep 60
done
PHASE="timeout_waiting_for_export"
printf '{"status":"timeout_waiting_for_final_prediction_export","finished_utc":"%s"}\n' "$(date -u +%FT%TZ)" > "$STATUS"
exit 2
