#!/usr/bin/env python3
"""One flight/class diagnostic per scheduler arm; max two evaluator workers."""
import json,sys
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); F=ROOT/'research/stage1_20261128/frequency'
sys.path.insert(0,str(ROOT))
from research.single_model import run_variant as RV
M=json.loads(Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/strong/screen_manifest.json').read_text())
selected=[]
for cl in ('forest','room','warehouse'):
 selected.append(next(x for x in M if x['cls']==cl))
for arm in ('p5_clean','p1_clean'):
 pool=F/'evals'/arm/'pool'; pool.mkdir(parents=True,exist_ok=True)
 for e in selected:
  z=pool/(Path(e['source']).name)
  if not z.exists(): z.symlink_to(e['source'])
 wasm=F/'builds'/f's1freq_{arm}'/'solution.wasm'
 scores=RV.run_guest_fast(wasm,pool,F/'evals'/arm/'runner',workers=2,name=arm)
 print(arm,scores,flush=True)
