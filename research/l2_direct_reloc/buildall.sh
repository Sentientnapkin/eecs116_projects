cd /data/backups/rganapa/Sebastian/eecs116_projects/research/l2_direct_reloc
./bld.sh rl0 src_rl_95.c "OR=1 RL=0" > logs/bl0.log 2>&1 &
./bld.sh rl95 src_rl_95.c "OR=1 RL=1" > logs/bl95.log 2>&1 &
./bld.sh rl98 src_rl_98.c "OR=1 RL=1" > logs/bl98.log 2>&1 &
./bld.sh rlnull src_rl_null.c "OR=1 RL=1" > logs/blnull.log 2>&1 &
wait; touch builds.done
