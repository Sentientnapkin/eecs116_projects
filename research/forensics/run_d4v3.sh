#!/bin/bash
# Re-run instrumented (track) production wasm on the 48 closed-loop dev flights to get DS_ROW/DS_TRACK logs
export TMPDIR=/tmp
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/v3_src/out/solution.wasm
SH=/data/backups/rganapa/Sebastian/eecs116_projects/research/forensics/cache_v3
F=/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/integration/factor_runs
one(){ fid=$1; d=/data/backups/rganapa/Sebastian/eecs116_projects/research/forensics/d4v3/$fid; mkdir -p $d; cd $d; [ -f report-solution/report.json ] && return
 env PYTHONPATH=/dev/shm/sebastian-vio/viobench XDG_CACHE_HOME=$SH VIOBENCH_COMPILE_LOCK=$SH/compile.lock OPENBLAS_NUM_THREADS=1 /data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python -B -m viobench evaluate $W $(readlink -f $F/$fid/pool/$fid.zip) > ev.log 2>&1; }
export -f one; export W SH F
ls $F | xargs -P 6 -I{} bash -c 'one {}'
