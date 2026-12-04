#!/bin/bash
# run_val.sh [EPISODE_GLOB] : release + debug r9 builds on the local validation episodes (run under agents/heavy.sh).
# Default: ~/data/r9test/*.zip (mkeps2.py, real rig + injected effects) + 6 unmodified ho240 flights (N=1200, default
# synthetic config). Output ~/r9val/<name>/{release,debug}/ (viobench report + guest stderr), wall time in wall.txt.
source "$HOME/.venv/bin/activate"
OUT=${OUT:-$HOME/r9val}; mkdir -p $OUT
EPS=${EPS:-"$(ls ~/data/r9test/*.zip) $(ls ~/data/ho240/*.zip | sed -n '11p;61p;111p;161p;211p;231p')"}
J=${J:-4}
for e in $EPS; do
  n=$(basename $e .zip)
  for b in release debug; do echo "$n $b $e"; done
done | xargs -P $J -L 1 bash -c 'n=$0; b=$1; e=$2; d='"$OUT"'/$n/$b; rm -rf $d; mkdir -p $d; cd $d;
  /usr/bin/time -f "%e" -o wall.txt viobench evaluate ~/ws_r9/r9_$b.wasm $e > log.txt 2>&1; echo "done $n $b $(cat wall.txt)s"'
