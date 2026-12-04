#!/bin/bash
# render_list.sh LISTFILE OUTDIR : render GT depth for each flight id in LISTFILE (one id per line) from ~/data/s3match
cd "$(dirname "$0")"
mkdir -p "$2"
while read -r id; do
  [ -z "$id" ] && continue; case "$id" in \#*) continue;; esac
  [ -f "$2/$id.npz" ] && continue
  /usr/bin/time -f "maxrss %M KB" nice -n 10 ~/.venv/bin/python render_gt.py ~/data/s3match/$id.zip "$2" 2>&1 | grep -E '^\{|maxrss|Error' | tail -3
done < "$1"
