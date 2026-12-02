"""python bld.py SHAPE PREC(f32|i8) STRIDE [slice] -> builds/SHAPE_PREC_sSTRIDE[_sl]/solution.wasm"""
import sys,shutil,subprocess,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
TC=Path('/data/backups/rganapa/Sebastian/tmp/viobench-toolchain');NAT=Path('/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native')
shape,prec,stride=sys.argv[1:4];sl='sl' in sys.argv[4:];rx='rx' in sys.argv[4:]
name=f'{shape}_{prec}_s{stride}'+('_sl' if sl else '')+('_rx' if rx else '');w=P/'builds'/name/'src'
if w.exists(): shutil.rmtree(w)
w.mkdir(parents=True);shutil.copy(P/'probe.c',w/'solution.c')
defs=f'-DSHAPE_HDR=\\"{P}/hdr/{shape}.h\\" -DBLOB=\\"{P}/blobs/{shape}_{prec}.bin\\" -DINT8={int(prec=="i8")} -DSTRIDE={stride} -DSLICE={int(sl)} -msimd128'
IM=((((P/'blobs'/f'{shape}_{prec}.bin').stat().st_size+48*2**20)>>16)+1)<<16
(w/'CMakeLists.txt').write_text(f'''cmake_minimum_required(VERSION 3.20)
project(h4probe C)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(VIOBENCH_NATIVE_DIR "" CACHE PATH "")
include(${{VIOBENCH_NATIVE_DIR}}/viobench_reactor.cmake)
viobench_solution(solution solution.c)
target_link_libraries(solution PRIVATE m)
target_compile_options(solution PRIVATE -O3 -msimd128 {'-mrelaxed-simd' if rx else ''})
target_link_options(solution PRIVATE -Wl,--initial-memory={IM})
target_compile_definitions(solution PRIVATE SHAPE_HDR="{P}/hdr/{shape}.h" BLOB="{P}/blobs/{shape}_{prec}.bin" INT8={int(prec=="i8")} STRIDE={stride} SLICE={int(sl)} RELAXED={int(rx)})
''')
for c in (['cmake','-S',str(w),'-B',str(w/'build'),f'-DCMAKE_TOOLCHAIN_FILE={TC}/wasi-sdk/share/cmake/wasi-sdk-p1.cmake',f'-DVIOBENCH_NATIVE_DIR={NAT}'],['cmake','--build',str(w/'build')]):
    p=subprocess.run(c,capture_output=True,text=True)
    if p.returncode: raise SystemExit(p.stdout[-3000:]+p.stderr[-3000:])
o=P/'builds'/name/'solution.wasm';shutil.copy(w/'build/solution.wasm',o)
print(o,o.stat().st_size/2**20,'MiB',hashlib.sha256(o.read_bytes()).hexdigest()[:12])
