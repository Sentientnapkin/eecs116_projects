#!/bin/bash
# dbg.sh : debug build (cache hit/miss counters to stderr) and one flight
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
bash $H/bld.sh $H/dbg/r5dbg.c $H/dbg/r5dbg.wasm "" "$F2" || exit 1
source ~/.venv/bin/activate; cd /tmp
python3 - <<'PY'
from viobench.tools.runner.engine import Engine
from viobench.tools.runner.sandbox import Limits, Sandbox
from viobench.tools.datasets.sources import episodes
import os, glob
H="/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip"
ep = next(iter(episodes([os.path.expanduser("~/data/s3match/s3v3te-ro-9300636.zip")])))
sb = Sandbox(H + "/dbg/r5dbg.wasm", Engine(), limits=Limits(), log_dir="/tmp/r5dbg_log")
c, fr = ep.adapt(sb.resolution); sb.init(c)
for i, (t, f, imu) in enumerate(ep.steps(fr)):
    sb.step(t, f, imu)
    if i > 420: break
PY
ls /tmp/r5dbg_log; cat /tmp/r5dbg_log/* | grep -E "R5|MISS" | head -50
