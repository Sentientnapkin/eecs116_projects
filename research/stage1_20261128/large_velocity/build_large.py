#!/usr/bin/env python3
"""Isolated Stage 1 A160ft synchronous inference build (no weight training)."""
from pathlib import Path
import subprocess, sys
F = Path(__file__).resolve().parent
period = int(sys.argv[1]) if len(sys.argv) > 1 else 1
assert period in (1, 10)
source = F / 'sources' / f'a160ft_p{period}'
r = subprocess.run([sys.executable, str(F/'make_large.py'), str(period)], text=True, capture_output=True)
if r.returncode: raise SystemExit(r.stdout+r.stderr)
tc='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'
native='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'
defs=(f'-DPRIOR_MODE=1 -DSTART_STD=2.0 -DSPEED_STD=1.0 -DAB_ZUPT=0 -DITER_UPD=1 '
      f'-DINV_LAT=0 -DINV_VZ=0 -DEDGE=0 -DSN=0 -DNS_GCOST=1 -DMAX_CLONES=8 -DMAX_OBS=10 '
      f'-DAN_ACE=1 -DAN_DTH=4.0 -DAN_CEF=6 -DEDGE=1 -DEDGE_MYTH=10.0 '
      f'-DFREQ_LARGE=1 -DFREQ_LARGE_PERIOD={period} -DGOV_FREE_DET=1 -DFREQ_LARGE_TRACE=1')
for cmd in [['cmake','-S',str(source),'-B',str(source/'build'),f'-DCMAKE_TOOLCHAIN_FILE={tc}',f'-DVIOBENCH_NATIVE_DIR={native}',f'-DCMAKE_C_FLAGS={defs}'], ['cmake','--build',str(source/'build')]]:
    q=subprocess.run(cmd,text=True,capture_output=True)
    if q.returncode: raise SystemExit(q.stdout[-5000:]+q.stderr[-5000:])
out=F/'builds'/f'a160ft_p{period}'/'solution.wasm'; out.parent.mkdir(parents=True,exist_ok=True)
out.write_bytes((source/'build'/'solution.wasm').read_bytes())
print(out)
