#!/bin/bash
# gtall.sh EVDIR POOL OUTDIR offsets
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/f4_super; mkdir -p $3
ls $2/*.zip | xargs -n1 basename | sed 's/.zip//' | xargs -P 24 -I{} /data/backups/rganapa/Sebastian/venv-teacher/bin/python -I gtres.py $1 $2 $3 $4 {}
touch $3/done
