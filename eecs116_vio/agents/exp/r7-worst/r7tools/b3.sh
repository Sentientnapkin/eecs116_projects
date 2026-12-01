#!/bin/bash
# b3: (1) default r7.c build = r5kc sha; (2) scene-gate calibration (R7G per flight, trap after frame 10); (3) gated tilt screens; (4) r5kc on fonew40
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-worst
source ~/.venv/bin/activate
bash $H/mk6.sh $H/r7.c $H/cands/r7def.wasm "" | tail -1
bash $H/../../heavy.sh bash $H/r7tools/dbgrun.sh r7.c "-DR7_FG=1 -DR7_FGDBG=2" ~/data/agents/r7g $(cat $H/r7tools/cal_ids.txt) | tail -1
printf "gt08|R7_TG=0.8 R7_TS=0.35|r7.c|$H/set_tilt.txt\ngt08s6|R7_TG=0.8 R7_TS=0.6|r7.c|$H/set_tilt.txt\nr5kc|MOVE_TILT_STD=0.15|r6x.c|$H/set_fonew40.txt\n" > $H/b3.txt
bash $H/r7tools/batch.sh $H/b3.txt
