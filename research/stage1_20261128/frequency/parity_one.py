#!/usr/bin/env python3
"""One-flight instrumentation parity check; writes only under Stage1 frequency/diagnostic."""
import json, os, sys
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
F=ROOT/'research/stage1_20261128/frequency'
sys.path.insert(0,str(ROOT))
from research.single_model import run_variant as RV
manifest=Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/strong/screen_manifest.json')
e=json.loads(manifest.read_text())[0]
archive=Path(e['source'])
for tag,wasm in [('baseline',F/'builds/s1freq_base/solution.wasm'),('instrumented',F/'builds/s1freq_instrumented/solution.wasm')]:
    pool=F/'diagnostic'/tag/'pool'; pool.mkdir(parents=True,exist_ok=True)
    link=pool/(archive.name)
    if link.exists() or link.is_symlink(): link.unlink()
    link.symlink_to(archive)
    out=F/'diagnostic'/tag/'eval'
    score=RV.run_guest_fast(wasm,pool,out,workers=2,name=tag)
    print(tag, score, flush=True)
