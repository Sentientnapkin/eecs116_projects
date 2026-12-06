cd /data/backups/rganapa/Sebastian/gen3
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/l2_direct_reloc
for n in rl0 rl95 rl98 rlnull; do for r in 0 1 2; do
 /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py l2_${n}_r$r $W/builds/${n}_r$r/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/r2_revisit/pool_room 12 > $W/logs/ev_${n}_r$r.log 2>&1
done; done; touch $W/ev.done
