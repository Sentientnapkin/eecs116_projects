#!/bin/bash
# Re-run instrumented (track) production wasm on the 48 closed-loop dev flights to get DS_ROW/DS_TRACK logs
export TMPDIR=/tmp
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/track_src/out/solution.wasm
SH=/dev/shm/sebastian-vio/guard-cache/fae0807aee0fbe20260c93e1ddcc228d63f9acc3b7a15aa592f46f73ff5e6981
F=/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/integration/factor_runs
one(){ fid=$1; d=/data/backups/rganapa/Sebastian/eecs116_projects/research/forensics/d4runs/$fid; mkdir -p $d; cd $d; [ -f report-solution/report.json ] && return
 env PYTHONPATH=/dev/shm/sebastian-vio/viobench XDG_CACHE_HOME=$SH VIOBENCH_COMPILE_LOCK=$SH/compile.lock OPENBLAS_NUM_THREADS=1 /data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python -B -m viobench evaluate $W $(readlink -f $F/$fid/pool/$fid.zip) > ev.log 2>&1; }
export -f one; export W SH F
ls $F | xargs -P 6 -I{} bash -c 'one {}'
