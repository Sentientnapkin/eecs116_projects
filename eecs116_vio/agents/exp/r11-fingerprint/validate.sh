#!/bin/bash
# validate.sh : build release+debug, evaluate on 4 local episodes, compare decoded FPs with fp_ref.py (run under heavy.sh)
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r11-fingerprint
source ~/.venv/bin/activate
bash $H/build.sh release | grep -E "^[0-9a-f]{64}|check"
DEFS="DEBUGX=1" bash $H/build.sh debug > /dev/null 2>&1
EPS="$HOME/data/r9test/r9_00_531.zip $HOME/data/r9test/r9_21_531.zip $HOME/data/r9test/r9_06_1314.zip $(ls ~/data/ho240/*.zip | sed -n '11p')"
for e in $EPS; do
  n=$(basename $e .zip); d=~/r11val/$n; rm -rf $d; mkdir -p $d/rel $d/dbg
  (cd $d/rel && viobench evaluate ~/ws_r11/r11_release.wasm $e > log.txt 2>&1) &
  (cd $d/dbg && viobench evaluate ~/ws_r11/r11_debug.wasm $e > log.txt 2>&1) &
  wait
  echo "== $n"
  python3 $H/fp_ref.py $e | sed 's/^[^ ]* //'
  grep -h FP1 $d/dbg/report-*/logs/*/stderr.txt
  python3 $H/decode_fp.py $d/rel/report-*/report.json --out $d/fp_table.json | tail -1
  python3 -c "import json,glob;m=json.load(open(glob.glob('$d/rel/report-*/report.json')[0]))['episodes'][0]['metrics'];print('finite', all(abs(v)<float('inf') for v in m.values() if isinstance(v,(int,float))), 'fuel max', json.load(open(glob.glob('$d/rel/report-*/report.json')[0]))['episodes'][0]['fuel_per_frame_max'])"
done
WS=ws_r11_clean bash $H/build.sh release | grep -E "^[0-9a-f]{64}"
