"""bld_y.py NAME "EXTRA DEFINES (k=v ...)" REP [src]  -> builds/NAME_rREP/solution.wasm (g38d100 flags + YR defs). tab: TAB=dpvo|gt"""
import sys,shutil,subprocess,hashlib,re
from pathlib import Path
Y=Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro/yr')
CM=Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/single_model/linejac/CMakeLists.txt')
TC=Path('/data/backups/rganapa/Sebastian/tmp/viobench-toolchain');NAT=Path('/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native')
name,extra,rep=sys.argv[1],sys.argv[2],int(sys.argv[3]); src=Path(sys.argv[4]) if len(sys.argv)>4 else Path(__import__('os').environ.get('YSRC',str(Y/'tavy.c')))
px=['0.6','0.606','0.594'][rep]
kv=dict(x.split('=') for x in extra.split()) if extra.strip() else {}
top=''
if kv.pop('YR','0')=='1':
    tab=kv.pop('TAB','dpvo'); top+=f'#define YR 1\n#define YR_TAB "{Y}/yr_{tab}.bin"\n'
for k,v in kv.items(): top+=f'#define {k} {v}\n'
w=Y/'builds'/f'{name}_r{rep}'/'src'
if w.parent.exists() and (w.parent/'solution.wasm').exists(): print('exists',w.parent); sys.exit()
if w.exists(): shutil.rmtree(w)
w.mkdir(parents=True)
s=src.read_text().replace('#define PIXEL_STD 0.6\n',f'#define PIXEL_STD {px}\n',1)
(w/'solution.c').write_text(top+s); shutil.copy(CM,w/'CMakeLists.txt')
flags='-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 -DP1A_CAL=1 -DVVP_DEFER=0 -DTA_MODE=0 -DGOV_B=3.8e6 -DDETECT_MIN_SCORE=100'
for c in (['cmake','-S',str(w),'-B',str(w/'build'),f'-DCMAKE_TOOLCHAIN_FILE={TC}/wasi-sdk/share/cmake/wasi-sdk-p1.cmake',f'-DVIOBENCH_NATIVE_DIR={NAT}',f'-DCMAKE_C_FLAGS={flags}'],['cmake','--build',str(w/'build')]):
    p=subprocess.run(c,capture_output=True,text=True)
    if p.returncode: raise SystemExit(p.stdout[-3000:]+p.stderr[-3000:])
o=w.parent/'solution.wasm';shutil.copy(w/'build/solution.wasm',o)
(w.parent/'flags.txt').write_text(extra+'\n'); print(o,hashlib.sha256(o.read_bytes()).hexdigest()[:16])
