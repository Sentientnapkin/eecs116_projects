#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/l2_direct_reloc
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
while [ ! -f train_zips/DONE ]; do sleep 10; done
ls train_zips/*.zip | xargs -P 28 -I{} sh -c 'b=$(basename {} .zip); [ -f prepd/$b.npz ] || '$PY' prep.py {} prepd/$b.tmp.npz && mv prepd/$b.tmp.npz prepd/$b.npz' > logs/prep.log 2>&1
touch prepd/DONE
