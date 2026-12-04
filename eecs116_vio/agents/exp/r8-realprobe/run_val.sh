#!/bin/bash
# run_val.sh : release + debug r8 builds on the local validation episodes (run under agents/heavy.sh).
# Episodes: ~/data/r8test/*.zip (mkeps.py) + 3 unmodified ho240 flights (1200 frames). Output ~/r8val/<name>/{release,debug}.
source "$HOME/.venv/bin/activate"
OUT=$HOME/r8val; mkdir -p $OUT
EPS="$(ls ~/data/r8test/*.zip) $(ls ~/data/ho240/*.zip | sed -n '10p;100p;200p')"
J=${J:-4}
for e in $EPS; do
  n=$(basename $e .zip)
  for b in release debug; do echo "$n $b $e"; done
done | xargs -P $J -L 1 bash -c 'n=$0; b=$1; e=$2; d='"$OUT"'/$n/$b; rm -rf $d; mkdir -p $d; cd $d;
  /usr/bin/time -f "%e" -o wall.txt viobench evaluate ~/ws_r8/r8_$b.wasm $e > log.txt 2>&1; echo "done $n $b $(cat wall.txt)s"'
# old probe on the unmodified 1200-frame flights: definition cross-check (probe/decode.py)
for e in $(ls ~/data/ho240/*.zip | sed -n '10p;100p;200p'); do
  n=$(basename $e .zip); d=$OUT/$n/oldprobe; rm -rf $d; mkdir -p $d; (cd $d && viobench evaluate /mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/submissions/probe_stage3.wasm $e > log.txt 2>&1) &
done; wait
