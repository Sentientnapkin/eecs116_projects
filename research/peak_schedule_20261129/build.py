#!/usr/bin/env python3
"""Build an isolated WASM from a generated C source using r2 flags."""
from pathlib import Path
import shutil, subprocess, sys
r = Path(__file__).resolve().parent
src = Path(sys.argv[1]).resolve()
name = sys.argv[2]
profile = name == 'fullprof'
b = r / ('build_' + name)
b.mkdir(exist_ok=True)
shutil.copy(src, b / 'solution.c')
shutil.copy('research/single_model/linejac/CMakeLists.txt', b / 'CMakeLists.txt')
flags = ' '.join('-D' + s for s in Path('eecs116_vio/agents/exp/r2-fuelexact/src/flags.txt').read_text().split())
flags += ' -DNS_RESERVE=400000' + (' -DR4PROF=1' if profile else '') + ' -mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000'
tc = '/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'
native = '/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'
for cmd in [['cmake', '-S', str(b), '-B', str(b / 'out'), f'-DCMAKE_TOOLCHAIN_FILE={tc}', f'-DVIOBENCH_NATIVE_DIR={native}', f'-DCMAKE_C_FLAGS={flags}'], ['cmake', '--build', str(b / 'out'), '-j1']]:
    subprocess.run(cmd, check=True)
shutil.copy(b / 'out/solution.wasm', r / (name + '.wasm'))
