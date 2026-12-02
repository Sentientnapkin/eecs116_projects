#!/bin/bash
# runF.sh POOLNAME names... : evaluate builds on pools/POOLNAME (3 reps), 4 streams x 34 workers; names list from args
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
S=$PWD; export S; export PN=$1; shift
ev(){ n=$1; for k in 0 1 2; do m=${n}_r$k; [ -f logs/$m.$PN.done ] && continue
 pool=$S/pools/$PN; [ $PN = val749 ] && pool=/data/backups/rganapa/Sebastian/gen3/pools/val749
 [ -f $S/builds/$m/solution.wasm ] || continue
 (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py st_$m $S/builds/$m/solution.wasm $pool 34 > $S/logs/$m.$PN.log 2>&1) && touch logs/$m.$PN.done; done; }
export -f ev
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'cd $S; ev {}'
touch logs/F.$PN.$$.done
