#!/usr/bin/env python3
"""Run exact baseline SN_DEBUG trace on first forest screen flight."""
import json,sys
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects');F=ROOT/'research/stage1_20261128/frequency'
sys.path.insert(0,str(ROOT))
from research.single_model import run_variant as RV
manifest=json.loads(Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/strong/screen_manifest.json').read_text())
e=next(x for x in manifest if x['cls']=='forest');pool=F/'evals/baseline_sn_debug/pool';pool.mkdir(parents=True,exist_ok=True)
p=pool/Path(e['source']).name
if not p.exists():p.symlink_to(e['source'])
print(RV.run_guest_fast(F/'builds/s1freq_baseline_sn_debug/solution.wasm',pool,F/'evals/baseline_sn_debug/runner',workers=2,name='baseline_sn_debug'))
