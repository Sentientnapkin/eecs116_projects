#!/bin/bash
# full.sh : (re)build release+debug, generate missing calibration episodes, run the full validation (under heavy.sh)
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r9-realprobe2
source ~/.venv/bin/activate
bash $H/build.sh release > ~/r9_build_release.txt 2>&1 || { tail ~/r9_build_release.txt; exit 1; }
DEFS="DEBUGX=1" bash $H/build.sh debug > ~/r9_build_debug.txt 2>&1 || { tail ~/r9_build_debug.txt; exit 1; }
grep -h "r9_.*wasm$" ~/r9_build_release.txt ~/r9_build_debug.txt
miss=""; for n in $(python -c "import sys; sys.path.insert(0,'$H'); import importlib; m=importlib.import_module('mkeps2'); print(' '.join(m.plan().keys()))" 2>/dev/null); do [ -f ~/data/r9test/$n.zip ] || miss="$miss,$n"; done
[ -n "$miss" ] && python $H/mkeps2.py ~/data/r9test --only ${miss#,} > ~/data/r9test_gen_more.log 2>&1
ls ~/data/r9test/*.zip | wc -l
rm -rf ~/r9val; bash $H/run_val.sh > ~/r9val_run.log 2>&1
python3 $H/calib_r9.py > ~/r9val_calib.txt 2>&1; tail -5 ~/r9val_calib.txt
python3 $H/cmpq.py ~/r9val > ~/r9val_cmpq.txt 2>&1; tail -10 ~/r9val_cmpq.txt
