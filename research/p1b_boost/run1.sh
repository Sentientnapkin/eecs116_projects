#!/bin/bash
# screen: trigger x action on val90, 3 reps (r0..r2 sources differ only by PIXEL_STD 0.6/0.606/0.594)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p1b_boost
FL=$(cat flags_base.txt)
declare -A TR=( [f25]="BST_FLOOR=25" [f30]="BST_FLOOR=30" [g2]="BST_GYRO=2000" )
declare -A AC=( [D]="BST_DET=0.4" [K]="BST_L3=1 BST_ITERS=3" [A]="BST_LVP=5" )
for t in f25 f30 g2; do for a in D K A; do for r in 0 1 2; do
  n=${t}_${a}_r$r
  [ -f logs/$n.val90.done ] && continue
  python3 mk.py $n "$FL ${TR[$t]} ${AC[$a]}" src/p_r$r.c >> logs/build.log 2>&1 && ./ev.sh $n val90
done; done; done
touch logs/run1.done
