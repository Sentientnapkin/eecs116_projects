#!/usr/bin/env python3
import json,sys
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects');F=ROOT/'research/stage1_20261128/frequency'
sys.path.insert(0,str(ROOT))
from research.single_model import run_variant as RV
manifest=json.loads(Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/strong/screen_manifest.json').read_text())
assert len(manifest)==24
for arm,wasm in [('baseline',F/'builds/s1freq_base/solution.wasm'),('p1_c2.23607',F/'builds/s1freq_slide_p1_c2.23607/solution.wasm')]:
 pool=F/'evals'/f'full24_{arm}'/'pool';pool.mkdir(parents=True,exist_ok=True)
 for e in manifest:
  p=pool/Path(e['source']).name
  if not p.exists():p.symlink_to(e['source'])
 print('START',arm,'episodes',len(manifest),'workers',2,'wasm',wasm,flush=True)
 scores=RV.run_guest_fast(wasm,pool,F/'evals'/f'full24_{arm}'/'runner',workers=2,name=f'full24_{arm}')
 print('DONE',arm,scores,flush=True)
