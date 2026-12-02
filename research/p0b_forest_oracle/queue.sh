#!/bin/bash
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/p0b_forest_oracle; cd $W
O="OR=1"
bash run1.sh base0 "OR=0"
bash run1.sh base1 "$O"
bash run1.sh bg "$O OR_BG_ON=1 OR_BG=0.003"
bash run1.sh ba "$O OR_BA_ON=1 OR_BA=0.03"
bash run1.sh ori_full "$O OR_ORI=1"
bash run1.sh ori_yaw "$O OR_ORI=2"
bash run1.sh ori_tilt "$O OR_ORI=3"
bash run1.sh bgba "$O OR_BG_ON=1 OR_BG=0.003 OR_BA_ON=1 OR_BA=0.03"
bash run1.sh prune_d20 "$O OR_PRUNE=1 OR_PRUNE_D=20"
bash run1.sh prune_d30 "$O OR_PRUNE=1 OR_PRUNE_D=30"
bash run1.sh prune_r05 "$O OR_PRUNE=2 OR_PRUNE_R=0.05"
bash run1.sh prune_r15 "$O OR_PRUNE=2 OR_PRUNE_R=0.15"
bash run1.sh all3 "$O OR_BG_ON=1 OR_BG=0.003 OR_BA_ON=1 OR_BA=0.03 OR_ORI=1"
echo DONE > queue.done
