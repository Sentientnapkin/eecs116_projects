#!/usr/bin/env python3
"""Summarize completed quality arms paired with existing exact oracles."""
import json,statistics
from pathlib import Path
H=Path(__file__).resolve().parent;B=H.parent/'high_accuracy_oracle_bundle/runs'
for cohort in ('screen','confirm'):
 print('\n'+cohort)
 for p in sorted((H/'runs'/cohort).glob('*/scores.json')):
  rows=[r for r in json.loads(p.read_text())['rows'] if not r.get('error')]
  if not rows:continue
  base='translation_tilt_rotation' if p.parent.name.endswith('rotation') else 'translation_tilt'
  ref={x['episode']:x for x in json.loads((B/cohort/base/'scores.json').read_text())['rows']}
  paired=[(x,ref[x['episode']]) for x in rows if x['episode'] in ref]
  if not paired:continue
  print(f'{p.parent.name:36s} n={len(paired):2d} ATE={statistics.mean(a["ate_full"] for a,b in paired):.5f} delta={statistics.mean(a["ate_full"]-b["ate_full"] for a,b in paired):+.5f}')
