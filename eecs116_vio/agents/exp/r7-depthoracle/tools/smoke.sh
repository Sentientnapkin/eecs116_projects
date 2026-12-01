#!/bin/bash
# smoke.sh FLIGHT ARM... : evaluate arms on one flight, print ATE and the ODEP counters from the guest's stderr
source ~/.venv/bin/activate
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-depthoracle
F=$1; shift
O=~/data/agents/r7smoke; mkdir -p $O
for w in "$@"; do
  rm -rf $O/$w; mkdir -p $O/$w; cd $O/$w
  viobench evaluate $H/$w.wasm ~/data/s3match/$F.zip > log 2>&1
  python3 -c "import json,glob;[print('$w',e['metrics']['ate_rmse'],e['fuel_per_frame_max']) for f in glob.glob('$O/$w/**/report.json',recursive=True) for e in json.load(open(f))['episodes']]"
  find $O/$w -name 'stderr*' | head -2; find $O/$w -name 'stderr*' | xargs -r grep -h ODEP | tail -3
done
