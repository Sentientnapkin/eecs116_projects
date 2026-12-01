from pathlib import Path
import hashlib, json, shutil, subprocess
R=Path(__file__).resolve().parent
G=Path('/data/backups/rganapa/Sebastian/gen3')
src=(G/'agents/anchors/base_sn.c').read_text()
needle='static void msckf_update(Obs *batch, int nbatch) {'
assert src.count(needle)==2
rank='''\n    /* Rank by squared endpoint image displacement, a cheap information proxy.\n       This is deliberately not derotated; strong rotation can misrank tracks. */\n#if RANK_CAP > 0\n    if (nbatch > RANK_CAP) {\n        for (int i = 0; i < RANK_CAP; ++i) {\n            int best = i; double top = -1;\n            for (int j = i; j < nbatch; ++j) {\n                Obs *o = &batch[j]; int last = o->n - 1;\n                double x = last > 0 ? o->x[last] - o->x[0] : 0;\n                double y = last > 0 ? o->y[last] - o->y[0] : 0;\n                double score = x*x + y*y;\n                if (score > top) { top = score; best = j; }\n            }\n            if (best != i) { Obs t = batch[i]; batch[i] = batch[best]; batch[best] = t; }\n        }\n        nbatch = RANK_CAP;\n    }\n#endif\n'''
src=src.replace(needle,needle+rank)
(R/'solution.c').write_text(src)
shutil.copy(G/'agents/anchors/builds/snace6e1/flags.txt',R/'anchor_flags.txt')
for fname in ['screen_manifest.json','confirm_manifest.json']:
 shutil.copy(G/'research/round4_20261127/strong'/fname,R/fname)
for panel in ['screen']:
 p=R/('rank2_'+panel);p.mkdir(exist_ok=True)
 for row in json.loads((R/(panel+'_manifest.json')).read_text()):
  q=p/(row['id']+'.zip')
  if not q.exists(): q.symlink_to(row['source'])
shutil.copy('/data/backups/rganapa/Sebastian/eecs116_projects/research/single_model/linejac/CMakeLists.txt',R/'CMakeLists.txt')
flags=(R/'anchor_flags.txt').read_text().strip()+' RANK_CAP=2'
(R/'candidate_flags.txt').write_text(flags+'\n')
tc='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake'
nat='/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native'
for cmd in [['cmake','-S',str(R),'-B',str(R/'build'),'-DCMAKE_TOOLCHAIN_FILE='+tc,'-DVIOBENCH_NATIVE_DIR='+nat,'-DCMAKE_C_FLAGS='+' '.join('-D'+x for x in flags.split())],['cmake','--build',str(R/'build')]]:
 subprocess.run(cmd,check=True)
print('wasm sha256',hashlib.sha256((R/'build/solution.wasm').read_bytes()).hexdigest())
