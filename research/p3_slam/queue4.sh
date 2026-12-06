#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p3_slam
for r in 1 2 3; do
bash run1.sh base1 "OR=1 OR_DIAG=1" v90 $r
bash run1.sh fg "OR=1 OR_SLAM=2 OR_SLAM_SLR=0.25" v90 $r
done
bash run1.sh gt5 "OR=1 OR_SLAM=1 OR_SLAM_NS=0.05 OR_SLAM_SL=0.05" v90 1
bash run1.sh gt5rel "OR=1 OR_SLAM=1 OR_SLAM_NS=0.05 OR_SLAM_SL=0.05 OR_SLAM_PAR=0.04 OR_SLAM_DMIN=1.5" v90 1
bash run1.sh fgrel "OR=1 OR_SLAM=2 OR_SLAM_SLR=0.25 OR_SLAM_PAR=0.04 OR_SLAM_DMIN=1.5" v90 1
echo DONE > queue4.done
