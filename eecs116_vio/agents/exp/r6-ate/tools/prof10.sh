#!/bin/bash
# prof10.sh : r4's PROF build on the 10 heldout_s3 flights with the highest r4 peak (prof.sh takes the heavy lock)
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip
F="s3v3te-ro-9300636 s3va-ro-9010175 s3te-ro-9010716 s3v3te-ro-9300648 s3va-fo-9010469 s3v3te-ro-9300784 s3v3te-ro-9300741 s3va-ro-9010113 s3v3te-ro-9300867 s3te-ro-9010728"
rm -rf ~/data/agents/r5p_prof; J=5 bash $H/tools/prof.sh $H/../r4-vscexact/prof/p_r4.wasm ~/data/agents/r5p_prof $F > /tmp/r5p_prof.log 2>&1
echo done; ls ~/data/agents/r5p_prof/*.npz | wc -l
