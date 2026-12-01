#!/usr/bin/env python3
"""Run one candidate or class-smoke set with two workers maximum."""
import json,sys
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects');F=ROOT/'research/stage1_20261128/frequency'
sys.path.insert(0,str(ROOT))
from research.single_model import run_variant as RV
arm=sys.argv[1] if len(sys.argv)>1 else 'p1_c1'
manifest=json.loads(Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/strong/screen_manifest.json').read_text())
selected=[]
for cl in ('forest','room','warehouse'):
 selected.append(next(x for x in manifest if x['cls']==cl))
pool=F/'evals'/f'sliding_{arm}'/'pool';pool.mkdir(parents=True,exist_ok=True)
for e in selected:
 p=pool/Path(e['source']).name
 if not p.exists():p.symlink_to(e['source'])
wasm=F/'builds'/f's1freq_slide_{arm}'/'solution.wasm'
if not wasm.exists():raise SystemExit(f'missing wasm {wasm}')
scores=RV.run_guest_fast(wasm,pool,F/'evals'/f'sliding_{arm}'/'runner',workers=2,name=f'sliding_{arm}')
print(scores)
