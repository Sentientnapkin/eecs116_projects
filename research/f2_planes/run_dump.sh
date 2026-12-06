#!/bin/bash
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/f2_planes
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py ${NAME:-f2rvd_g38} $W/builds/${B:-rvd_g38}/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/r2_revisit/pool_room 22 > $W/logs/rvdump_${NAME:-f2rvd_g38}.log 2>&1
for d in /data/backups/rganapa/Sebastian/gen3/evals/${NAME:-f2rvd_g38}/*/*/s3v3va-*; do grep -h "^RVD" $d/report/logs/*/stderr.txt > $W/${DD:-data}/$(basename $d).rvd; done
touch $W/rvdump_${NAME:-f2rvd_g38}.done
