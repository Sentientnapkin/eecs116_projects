P=/data/backups/rganapa/Sebastian/eecs116_projects/research/h5_inertial_stack
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf
for r in 0 1 2; do (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py h5_sf80_r$r /data/backups/rganapa/Sebastian/eecs116_projects/research/s2_iter/builds/s2_sf80_r$r/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro/pool61 4 > $P/logs/e_sf80_$r.log 2>&1); done; touch $P/done/sf80ref
