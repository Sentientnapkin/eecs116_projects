cd /data/backups/rganapa/Sebastian/eecs116_projects/research/f4_super
for b in s1_r0 s05_r0 sneg_r0; do ./ev.sh $b /data/backups/rganapa/Sebastian/eecs116_projects/research/f4_super/../final_accum/pools/val90 ${b}_v90 20; ./ev.sh $b /data/backups/rganapa/Sebastian/eecs116_projects/research/f4_super/../p0b_forest_oracle/pool ${b}_fo 20; done
touch res/q2.done
