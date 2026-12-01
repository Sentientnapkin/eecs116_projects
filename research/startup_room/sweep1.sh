#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/startup_room
MK=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
b(){ n=$1; shift; [ -f builds/$n/solution.wasm ] || $MK mk.py $n "$*" es.c >/dev/null 2>&1; ./ev.sh $n val90; }
b es0
b pix3t3 ES_PIX_K=3.0 ES_PIX_T=3.0
b pix2t2 ES_PIX_K=2.0 ES_PIX_T=2.0
b hold1 ES_HOLD_T=1.0
b hold2 ES_HOLD_T=2.0
b re05 ES_RE_K=0.5 ES_RE_T=3.0
b re2 ES_RE_K=2.0 ES_RE_T=3.0
b eig100 ES_EIG_K=100.0 ES_EIG_T=3.0
echo done > logs/sweep1.fin
