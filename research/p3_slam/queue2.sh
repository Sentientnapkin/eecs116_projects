#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p3_slam
while [ ! -f queue.done ]; do sleep 20; done
bash run1.sh fg "OR=1 OR_SLAM=2 OR_SLAM_SLR=0.25" forest
bash run1.sh fh "OR=1 OR_SLAM=2 OR_SLAM_SLR=0.5" forest
bash run1.sh fi "OR=1 OR_SLAM=2 OR_SLAM_SLR=0.25 OR_SLAM_PX=1.5" forest
echo DONE > queue2.done
