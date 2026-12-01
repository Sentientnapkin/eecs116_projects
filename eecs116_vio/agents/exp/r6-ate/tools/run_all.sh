#!/bin/bash
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip
bash $H/tools/run_h52.sh > $H/par_h52.txt 2>&1
bash $H/tools/run_rest.sh > $H/par_rest.txt 2>&1
echo finished
