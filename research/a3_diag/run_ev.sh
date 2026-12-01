#!/bin/bash
# run_ev.sh : build + eval (val90) injection arms x 3 reps ; resumable
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/a3_diag
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
cd $W
for rep in 0 1 2; do
 px=(0.6 0.606 0.612)
 for arm in a3 a2 ft; do
  n=inj_${arm}_$rep
  [ -f logs/$n.done ] && continue
  [ -f builds/$n/solution.wasm ] || ./bld.sh $arm $rep ${px[$rep]} >> logs/build.log 2>&1
  while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
  cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py ij_${arm}_$rep $W/builds/$n/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj/pools/val90 8 > $W/logs/$n.log 2>&1 && touch $W/logs/$n.done
  cd $W
 done
done
touch logs/all.done
