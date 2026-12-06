cd /data/backups/rganapa/Sebastian/eecs116_projects/research/h5_inertial_stack
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
for c in 0 1 2 3; do $PY -B ana_c.py $c 4 > logs/c_$c.log 2>&1 & done; wait
$PY -B ana_c.py > logs/c.log 2>&1; touch done/c
