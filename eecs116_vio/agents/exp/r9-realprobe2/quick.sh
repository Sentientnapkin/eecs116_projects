#!/bin/bash
# quick.sh WASM EP... : debug runs, print the raw statistics (development helper)
source ~/.venv/bin/activate
W=$1; shift
for e in "$@"; do
  n=$(basename $e .zip); d=~/r9quick/$n; rm -rf $d; mkdir -p $d; cd $d
  /usr/bin/time -f "wall %e s" viobench evaluate $W $e > log.txt 2>&1; tail -1 log.txt
  echo "== $n"; grep -h "RAWM\|RAWE\|PROBEL\|RAWF" report-*/logs/*/stderr.txt
done
