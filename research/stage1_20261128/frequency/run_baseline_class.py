#!/usr/bin/env python3
"""Exact baseline screen one flight/class telemetry; two evaluator workers maximum."""
import json,sys
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects');F=ROOT/'research/stage1_20261128/frequency'
sys.path.insert(0,str(ROOT))
from research.single_model import run_variant as RV
M=json.loads(Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/strong/screen_manifest.json').read_text())
pool=F/'evals'/'baseline'/'pool';pool.mkdir(parents=True,exist_ok=True)
for cl in ('forest','room','warehouse'):
 e=next(x for x in M if x['cls']==cl);z=pool/Path(e['source']).name
 if not z.exists():z.symlink_to(e['source'])
score=RV.run_guest_fast(F/'builds/s1freq_instrumented/solution.wasm',pool,F/'evals/baseline/runner',workers=2,name='baseline')
print(score)
