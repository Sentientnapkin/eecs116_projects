#!/bin/bash
# r13 local validation: build the injected-table wasm, run stage B and it on 4 flights, report jsons in ~/r13val
set -e
source ~/.venv/bin/activate
R=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp
cd $R/r13-errfit
DISPATCH=$R/r13-errfit/dispatch13.c EXTRA_I=-I$R/r13-errfit/inj bash bundle13.sh $R/r12-dispatch/specB.txt $R/r12-dispatch/bundle/tabB.h $R/r13-errfit/inj/r13inj.wasm
EPS="$HOME/data/r10/px10/rp10_05_ro_579.zip $HOME/data/r10/px10/rp10_19_wa_968.zip $HOME/data/r10/px10/rp10_00_ro_1100.zip $HOME/data/s3match/s3te-fo-9011115.zip"
mkdir -p ~/r13val/B ~/r13val/I
[ -f ~/r13val/B/report-stageB/report.json ] || (cd ~/r13val/B && viobench evaluate $R/r12-dispatch/stageB.wasm $EPS 2>&1 | tail -2)
(rm -rf ~/r13val/I/*; cd ~/r13val/I && viobench evaluate $R/r13-errfit/inj/r13inj.wasm $EPS 2>&1 | tail -2)
DISPATCH=$R/r13-errfit/dispatch13.c EXTRA_I=-I$R/r13-errfit/srv bash bundle13.sh $R/r12-dispatch/specB.txt $R/r12-dispatch/bundle/tabB.h $R/r13-errfit/r13u1.wasm
viobench check $R/r13-errfit/r13u1.wasm 2>&1 | tail -1
echo DONE
