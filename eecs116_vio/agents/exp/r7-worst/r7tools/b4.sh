#!/bin/bash
# b4: scene-gate calibration (RGB stats, trap after frame R7_FGN) + forest knob screens with the gate forced on, on set_fo67
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-worst
bash $H/../../heavy.sh bash $H/r7tools/dbgrun.sh r7.c "-DR7_FG=1 -DR7_FGDBG=2 -DR7_FGN=20" ~/data/agents/r7g2 $(cat $H/r7tools/cal_ids.txt) > /dev/null 2>&1
printf "f_lvp6|R7_FG=1 R7_FGTH=-1 R7_FGC=0 R7_F_PERIOD=6 R7_F_GAP=5 R7_F_PSCALE=1.7|r7.c|$H/set_fo67.txt\nf_lvz07|R7_FG=1 R7_FGTH=-1 R7_FGC=0 R7_F_LVZ=0.7|r7.c|$H/set_fo67.txt\nf_weak|R7_FG=1 R7_FGTH=-1 R7_FGC=0 R7_F_PSCALE=2.7|r7.c|$H/set_fo67.txt\n" > $H/b4.txt
bash $H/r7tools/batch.sh $H/b4.txt
