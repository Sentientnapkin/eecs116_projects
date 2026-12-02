cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p1a_spikes
for n in "$@"; do python3 ../wscore.py fa_${n}_r0+fa_${n}_r1+fa_${n}_r2 2>/dev/null | tail -1 | sed "s/^fa_[^ ]*/$n/"; done
