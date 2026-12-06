#!/usr/bin/env python3
"""Build a bounded isolated synchronous sliding inference arm."""
from pathlib import Path
import subprocess,sys
F=Path(__file__).resolve().parent;p=int(sys.argv[1]);corr=float(sys.argv[2]); name=f's1freq_slide_p{p}_c{corr:g}'
source=F/'builds'/name/'src';tc='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake';native='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'
# Regenerate from the immutable anchor source on every call.
r=subprocess.run([sys.executable,str(F/'make_sliding.py'),str(p),str(corr)],text=True,capture_output=True)
if r.returncode: raise SystemExit(r.stdout+r.stderr)
defs=f'-DPRIOR_MODE=1 -DSTART_STD=2.0 -DSPEED_STD=1.0 -DAB_ZUPT=0 -DITER_UPD=1 -DINV_LAT=0 -DINV_VZ=0 -DEDGE=0 -DSN=1 -DNS_GCOST=1 -DMAX_CLONES=8 -DMAX_OBS=10 -DAN_ACE=1 -DAN_DTH=4.0 -DAN_CEF=6 -DEDGE=1 -DEDGE_MYTH=10.0 -DFREQ_SLIDE=1 -DFREQ_SLIDE_PERIOD={p} -DFREQ_SLIDE_CORR={corr:g} -DSN_DEBUG=1 -DSLIDE_TRACE=1'
for cmd in [['cmake','-S',str(source),'-B',str(source/'build'),f'-DCMAKE_TOOLCHAIN_FILE={tc}',f'-DVIOBENCH_NATIVE_DIR={native}',f'-DCMAKE_C_FLAGS={defs}'],['cmake','--build',str(source/'build')]]:
 q=subprocess.run(cmd,text=True,capture_output=True)
 if q.returncode: raise SystemExit(q.stdout[-4000:]+q.stderr[-4000:])
out=F/'builds'/name/'solution.wasm';out.write_bytes((source/'build'/'solution.wasm').read_bytes());print(out)
