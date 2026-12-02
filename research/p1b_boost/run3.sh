#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p1b_boost
FL=$(cat flags_base.txt)
python3 mk.py f25_K_stats "$FL BST_FLOOR=25 BST_L3=1 BST_ITERS=3 BST_STATS=1" src/p_r0.c >> logs/build.log 2>&1 && ./ev.sh f25_K_stats val90
./ev.sh f25_K_r0 val749
touch logs/run3.done
