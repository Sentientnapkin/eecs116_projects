#!/bin/bash
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_ac
export CUDA_VISIBLE_DEVICES=7
for cfg in "400 1500 0" "200 1500 1" "200 1500 2" "200 384 1" "200 384 2"; do set -- $cfg
  t=A_W$1_n$2_s$3; [ -f res/$t.json ] || $PY train.py --W $1 --nfl $2 --seed $3 --mse_steps 12000 --nll_steps 8000 > logs/$t.log 2>&1
  $PY corr.py $t > /dev/null
done; echo done > logs/extra.done
