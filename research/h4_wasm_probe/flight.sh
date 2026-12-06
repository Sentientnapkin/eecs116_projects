#!/bin/bash
# flight.sh BUILDNAME : check + 1 flight (server_twin_24 first zip)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/h4_wasm_probe
Z=/data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin/pools/server_twin_24/s3v3tr-fo-9309032.zip
VB=/data/backups/rganapa/Sebastian/venv-teacher/bin/viobench
mkdir -p runs/f_$1; cd runs/f_$1
$VB check ../../builds/$1/solution.wasm > check.log 2>&1
$VB evaluate ../../builds/$1/solution.wasm $Z > eval.log 2>&1
touch done
