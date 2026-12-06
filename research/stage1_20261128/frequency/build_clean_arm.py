#!/usr/bin/env python3
"""Build clean scheduler-only period arm for instrumentation parity."""
import subprocess,sys
from pathlib import Path
F=Path(__file__).resolve().parent;p=int(sys.argv[1]);name=f's1freq_p{p}_clean';src=F/'builds'/name/'src';src.mkdir(parents=True,exist_ok=True)
inst=F/'builds'/'s1freq_instrumented'/'src'/'solution.c'
# Remove telemetry from the pinned source by recreating it from the original baseline source.
import shutil
s=Path('/data/backups/rganapa/Sebastian/gen3/agents/anchors/base_sn.c').read_text();(src/'solution.c').write_text(s)
shutil.copy(F/'builds/s1freq_base/src/CMakeLists.txt',src/'CMakeLists.txt')
tc='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake';native='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'
defs=f'-DPRIOR_MODE=1 -DSTART_STD=2.0 -DSPEED_STD=1.0 -DAB_ZUPT=0 -DITER_UPD=1 -DINV_LAT=0 -DINV_VZ=0 -DEDGE=0 -DSN=1 -DNS_GCOST=1 -DMAX_CLONES=8 -DMAX_OBS=10 -DAN_ACE=1 -DAN_DTH=4.0 -DAN_CEF=6 -DEDGE=1 -DEDGE_MYTH=10.0 -DLV_PERIOD={p} -DTC_GAP={p-1}'
for cmd in [['cmake','-S',str(src),'-B',str(src/'build'),f'-DCMAKE_TOOLCHAIN_FILE={tc}',f'-DVIOBENCH_NATIVE_DIR={native}',f'-DCMAKE_C_FLAGS={defs}'],['cmake','--build',str(src/'build')]]:
 r=subprocess.run(cmd,text=True,capture_output=True)
 if r.returncode: raise SystemExit(r.stdout[-4000:]+r.stderr[-4000:])
out=F/'builds'/name/'solution.wasm';out.write_bytes((src/'build'/'solution.wasm').read_bytes());print(out)
