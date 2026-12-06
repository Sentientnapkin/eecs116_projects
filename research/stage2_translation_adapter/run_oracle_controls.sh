#!/usr/bin/env bash
set -euo pipefail
ROOT="/data/backups/rganapa/Sebastian/eecs116_projects"
PY="/data/backups/rganapa/Sebastian/venv-teacher/bin/python"
HERE="$ROOT/research/stage2_translation_adapter"
STATUS="$HERE/artifacts/local_oracle/oracle_controls_launcher_status.json"
mkdir -p "$HERE/artifacts/local_oracle"
PHASE="starting"
fail_status() { rc=$?; if [[ $rc -ne 0 ]]; then "$PY" - "$STATUS" "$PHASE" "$rc" <<'PYFAIL'
import datetime,json,sys
p,phase,code=sys.argv[1:]; json.dump({'status':'failed','phase':phase,'exit_code':int(code),'failed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},open(p,'w'),indent=2);open(p,'a').write('\n')
PYFAIL
fi; }
trap fail_status EXIT
PHASE="building_label_only_oracle_artifact"
printf '{"status":"%s","started_utc":"%s"}\n' "$PHASE" "$(date -u +%FT%TZ)" > "$STATUS"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" "$HERE/build_local_oracle_labels.py" > "$HERE/artifacts/local_oracle/build_labels.log" 2>&1
for sigma in 0.35 0.02; do
 tag=sigma_$(echo "$sigma" | tr '.' 'p')
 PHASE="running_oracle_sigma_$tag"
 mkdir -p "$HERE/artifacts/local_oracle/$tag"
 printf '{"status":"%s","started_utc":"%s"}\n' "$PHASE" "$(date -u +%FT%TZ)" > "$STATUS"
 if ! "$PY" - "$HERE/artifacts/local_oracle/$tag/fusion_status.json" "$HERE/artifacts/local_oracle/gt_k10_labels.json" "$sigma" <<'PYRESUME'
import hashlib,json,sys,os
status,artifact,sigma=sys.argv[1:]
try:
 s=json.load(open(status)); h=hashlib.sha256(open(artifact,'rb').read()).hexdigest()
 ok=s.get('status')=='complete' and s.get('local_oracle_label_artifact') is True and s.get('prediction_sha256')==h and abs(float(s.get('covariance_sigma_m',-1))-float(sigma))<1e-9
except Exception: ok=False
raise SystemExit(0 if ok else 1)
PYRESUME
 then
   timeout 7200s env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" "$HERE/fusion_harness.py" --local-oracle-label-artifact --predictions "$HERE/artifacts/local_oracle/gt_k10_labels.json" --sigma "$sigma" --output-root "$HERE/artifacts/local_oracle/$tag/builds" --status-output "$HERE/artifacts/local_oracle/$tag/fusion_status.json" > "$HERE/artifacts/local_oracle/$tag/run.log" 2>&1
 fi
done
PHASE="summarizing_oracle_controls"
"$PY" "$HERE/summarize_oracle_controls.py" > "$HERE/artifacts/local_oracle/oracle_control_summary.log" 2>&1
"$PY" - "$STATUS" "$HERE/artifacts/local_oracle/oracle_control_summary.json" <<'PY'
import datetime,hashlib,json,sys
p,s=sys.argv[1:];x=json.load(open(s));o={'status':'complete','completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'summary_path':s,'summary_sha256':hashlib.sha256(open(s,'rb').read()).hexdigest(),'flights':len(x['flight_ids']),'sigma_tags':sorted(x['sigma_results'])}
json.dump(o,open(p,'w'),indent=2);open(p,'a').write('\n')
PY
PHASE="complete"
