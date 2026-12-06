cd /data/backups/rganapa/Sebastian/eecs116_projects/research/f4_super
for cfg in "vp15 8 1 0.15" "vp40 8 1 0.4"; do set -- $cfg; cat fo_list.txt | xargs -P 20 -I{} ./sm1.sh {} $1 $2 $3 $4; done
touch res/smq.done
