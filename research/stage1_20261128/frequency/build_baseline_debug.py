#!/usr/bin/env python3
"""Rebuild exact baseline with SN output tracing only for first-prediction parity."""
import shutil,subprocess
from pathlib import Path
F=Path(__file__).resolve().parent;out=F/'builds'/'s1freq_baseline_sn_debug';src=out/'src';src.mkdir(parents=True,exist_ok=True)
shutil.copy('/data/backups/rganapa/Sebastian/gen3/agents/anchors/base_sn.c',src/'solution.c')
shutil.copy('/data/backups/rganapa/Sebastian/eecs116_projects/research/single_model/linejac/CMakeLists.txt',src/'CMakeLists.txt')
tc='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake';native='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'
defs='-DPRIOR_MODE=1 -DSTART_STD=2.0 -DSPEED_STD=1.0 -DAB_ZUPT=0 -DITER_UPD=1 -DINV_LAT=0 -DINV_VZ=0 -DEDGE=0 -DSN=1 -DNS_GCOST=1 -DMAX_CLONES=8 -DMAX_OBS=10 -DAN_ACE=1 -DAN_DTH=4.0 -DAN_CEF=6 -DEDGE=1 -DEDGE_MYTH=10.0 -DSN_DEBUG=1'
for cmd in [['cmake','-S',str(src),'-B',str(src/'build'),f'-DCMAKE_TOOLCHAIN_FILE={tc}',f'-DVIOBENCH_NATIVE_DIR={native}',f'-DCMAKE_C_FLAGS={defs}'],['cmake','--build',str(src/'build')]]:
 r=subprocess.run(cmd,text=True,capture_output=True)
 if r.returncode:raise SystemExit(r.stdout[-4000:]+r.stderr[-4000:])
(out/'solution.wasm').write_bytes((src/'build'/'solution.wasm').read_bytes());print(out/'solution.wasm')
