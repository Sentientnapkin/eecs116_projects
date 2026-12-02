cd /data/backups/rganapa/Sebastian/eecs116_projects/research/f4_super
cat fo_list.txt | xargs -P 24 -I{} ./sm1.sh {} vp0 8 1 0
touch res/smq2.done
