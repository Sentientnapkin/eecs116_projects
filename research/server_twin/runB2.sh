#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
S=$PWD
ev(){ n=$1; for k in 0 1 2; do m=${n}_r$k; [ -f logs/$m.v2.done ] && continue
 (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py st_$m $S/builds/$m/solution.wasm $S/pools/v2_72 36 > $S/logs/$m.v2.log 2>&1) && touch logs/$m.v2.done; done; }
export -f ev; export S
printf '%s\n' fc2nodef fc2ta3g7 cal40 cal40ta0 vd0 a13 a16 a20 gb36 gb32 rc100 rc70 fc2g7 | xargs -P 3 -I{} bash -c 'cd $S; ev {}'
touch logs/B2.done
