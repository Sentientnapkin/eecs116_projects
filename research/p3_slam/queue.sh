#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p3_slam
O="OR=1 OR_SLAM"
bash run1.sh base1 "OR=1 OR_DIAG=1" forest
bash run1.sh gt0 "OR=1 OR_SLAM=1 OR_SLAM_NS=0" forest
bash run1.sh gt5 "OR=1 OR_SLAM=1 OR_SLAM_NS=0.05 OR_SLAM_SL=0.05" forest
bash run1.sh gt10 "OR=1 OR_SLAM=1 OR_SLAM_NS=0.10 OR_SLAM_SL=0.10" forest
bash run1.sh fa "OR=1 OR_SLAM=2 OR_SLAM_SLR=0.03" forest
bash run1.sh fb "OR=1 OR_SLAM=2 OR_SLAM_SLR=0.10" forest
bash run1.sh fc "OR=1 OR_SLAM=2 OR_SLAM_SLR=0.03 OR_SLAM_TTL=200" forest
bash run1.sh fd "OR=1 OR_SLAM=2 OR_SLAM_SLR=0.03 OR_SLAM_TTL=400" forest
bash run1.sh fe "OR=1 OR_SLAM=2 OR_SLAM_SLR=0.0 OR_SLAM_SL=0.0" forest
for r in 1 2 3; do
bash run1.sh base1 "OR=1 OR_DIAG=1" v90 $r
bash run1.sh fa "OR=1 OR_SLAM=2 OR_SLAM_SLR=0.03" v90 $r
done
bash run1.sh gt5 "OR=1 OR_SLAM=1 OR_SLAM_NS=0.05 OR_SLAM_SL=0.05" v90 1
echo DONE > queue.done
