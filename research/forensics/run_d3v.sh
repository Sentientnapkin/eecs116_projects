#!/bin/bash
# instrumented v3 wasm on the 82 val90 flights -> DS_ROW/DS_POST/DS_TRACK logs (the originals were not retained)
export TMPDIR=/tmp
R=/data/backups/rganapa/Sebastian/eecs116_projects/research
W=$R/snace_residual_motion/dataset/v3_src/out/solution.wasm
SH=$R/forensics/cache_v3
one(){ fid=$1; d=$R/forensics/d3v3/$fid; mkdir -p $d; cd $d; [ -f report-solution/report.json ] && return
 env PYTHONPATH=/dev/shm/sebastian-vio/viobench XDG_CACHE_HOME=$SH VIOBENCH_COMPILE_LOCK=$SH/compile.lock OPENBLAS_NUM_THREADS=1 /data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python -B -m viobench evaluate $W $R/snace_residual_motion/dataset/val90_pool/$fid.zip > ev.log 2>&1; }
export -f one; export W SH R
ls $R/snace_residual_motion/dataset/val90_pool | sed 's/.zip//' | xargs -P 6 -I{} bash -c 'one {}'
