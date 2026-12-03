#!/bin/bash
# post.sh : calibration table + metric-channel Monte Carlo + wasm copy (after full.sh)
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r9-realprobe2
source ~/.venv/bin/activate
python3 $H/calib_r9.py --json ~/r9val_rows.json > $H/val_calib.txt 2>&1
python3 $H/caltab.py ~/r9val_rows.json > $H/val_caltab.txt 2>&1
cp ~/r9val_cmpq.txt $H/val_rawfits.txt
python3 $H/simmetric.py 200 > $H/val_simmetric.txt 2>&1
cp ~/ws_r9/r9_release.wasm $H/r9-realprobe2.wasm; sha256sum $H/r9-realprobe2.wasm
