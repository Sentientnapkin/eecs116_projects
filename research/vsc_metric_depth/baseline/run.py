import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[3]; D=Path(__file__).resolve().parent
S=R/'Final Project/classical_vio/snace_vsc'; import ast
tree=ast.parse((R/'research/stage1_20261128/depth_validation/run_24_screen.py').read_text()); ids=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EPISODES' for t in n.targets)); C={k:{'evaluator_zip':'/data/backups/rganapa/Sebastian/gen3/out/keep/'+k+'.zip'} for k in ids}
D.joinpath('pool').mkdir(exist_ok=True)
for k,v in C.items():
 p=D/'pool'/f'{k}.zip'; target=Path(v['evaluator_zip']); assert target.exists(); p.symlink_to(target) if not p.exists() else None
src=(S/'solution.c').read_text(); start=src.index('static int triangulate('); end=src.index('\n#define MAX_ROWS',start); part=src[start:end]
part=part.replace('    double A[9] = {0}', '''    static long counts[6]; static int last = -1;
    if (frame_no % 200 == 0 && frame_no != last) { fprintf(stderr, "TRID %d %ld %ld %ld %ld %ld %ld\\n", frame_no, counts[0],counts[1],counts[2],counts[3],counts[4],counts[5]); last = frame_no; }
    counts[0]++;
    double A[9] = {0}''')
part=part.replace('if (lmin < tri_min_eig * lmax) return 0;', 'if (lmin < tri_min_eig * lmax) { counts[1]++; return 0; }')
part=part.replace('if (!solve3(A, b, pf)) return 0;', 'if (!solve3(A, b, pf)) { counts[2]++; return 0; }')
part=part.replace('if (pc[2] < 1e-3) return 0;', 'if (pc[2] < 1e-3) { counts[3]++; return 0; }')
part=part.replace('if (!solve3(JtJ, Jtr, step)) return 0;', 'if (!solve3(JtJ, Jtr, step)) { counts[2]++; return 0; }')
part=part.replace('if (!(pc[2] > MIN_DEPTH && pc[2] < MAX_DEPTH)) return 0;', 'if (!(pc[2] > MIN_DEPTH && pc[2] < MAX_DEPTH)) { counts[4]++; return 0; }')
part=part.replace('    return 1;\n}', '    counts[5]++; return 1;\n}')
for name,text in [('control',src),('instrumented',src[:start]+part+src[end:])]:
 work=D/name; work.mkdir(exist_ok=True); (work/'solution.c').write_text(text); shutil.copy(S/'CMakeLists.txt',work/'CMakeLists.txt')
 tool='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'; native='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'
 for cmd in (['cmake','-S',str(work),'-B',str(work/'build'),f'-DCMAKE_TOOLCHAIN_FILE={tool}',f'-DVIOBENCH_NATIVE_DIR={native}'],['cmake','--build',str(work/'build')]): subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
 shutil.copy(work/'build/solution.wasm',work/'solution.wasm')
 print(name,hashlib.sha256((work/'solution.wasm').read_bytes()).hexdigest(),flush=True)
sys.path.insert(0,str(R)); from research.single_model.run_variant import run_guest_fast
for name,wasm in [('control',D/'control/solution.wasm'),('instrumented',D/'instrumented/solution.wasm'),('packaged',S/'snace_vsc.wasm')]:
 print('RUN',name,flush=True); run_guest_fast(wasm,D/'pool',D/'runs',workers=2,name=name)
