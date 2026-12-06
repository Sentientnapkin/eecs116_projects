#!/usr/bin/env python3
"""Create new seeded meshes and a frozen 12-flight validation cohort."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
HOST=ROOT.parent
ASSETS=HERE/'assets'
PROTECTED=ROOT/'research/stage2_depth_full/membership_full.json'
GATES=ROOT/'research/vsc_metric_depth/gates/confirmation_summary.json'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def scene(job):
    name, seed=job
    template=HOST/'gen3/scenes'/f'{name}-021.py'
    text=template.read_text()
    modified,n=re.subn(r'^SEED = \d+$',f'SEED = {seed}',text,flags=re.MULTILINE)
    assert n==1
    program=ASSETS/f'{name}-{seed}.py'
    program.write_text(modified)
    glb=program.with_suffix('.glb')
    if not glb.exists():
        temp=ASSETS/f'{name}-{seed}-build.glb'
        with program.with_suffix('.log').open('w') as log:
            subprocess.run([HOST/'blender/blender-5.3.0-linux-x64/blender','-b',
                '--factory-startup','-t','3','-P',program,'--',temp],
                stdout=log,stderr=subprocess.STDOUT,check=True)
        temp.replace(glb)
    print(glb,flush=True)
    return name,seed,glb,'sha256:'+digest(glb)


def main():
    ASSETS.mkdir(exist_ok=True)
    data=json.loads(PROTECTED.read_text())
    used={r['asset_key'] for mode in ('train','val') for r in data[mode]}
    used.update(r['cohort']['asset_key'] for r in json.loads(GATES.read_text())['flights'])
    old=json.loads((ROOT/'research/vsc_metric_depth/followup/diagnostics.json').read_text())
    used.update(r['asset_key'] for r in old['flights'])
    lineup=[(name,seed) for name in ('forest','warehouse') for seed in (711,712)]
    with ThreadPoolExecutor(max_workers=2) as worker:
        assets=list(worker.map(scene,lineup))
    new={key for _,_,_,key in assets}
    assert len(new)==4 and not used&new
    roster=json.loads((ROOT/'gen3/cfg/roster4.json').read_text())['flights']
    rows=[]
    for name,task_seed,glb,key in assets:
        for style, regime in [('hover','benchmark'),('mid-flight','benchmark'),('mid-flight','free-yaw')]:
            template=next(r for r in roster if r['split']=='val' and r['setting_class']==name
                          and r['start']==style and r['regime']==regime)
            idx=len(rows)
            eid=f'vsc-depth-val-{name[:2]}-{task_seed}-{idx:02d}'
            rows.append(dict(template,id=eid,seed=9907110+idx,scene=f'{name}-{task_seed}',
                scene_variant=f'{name}-{task_seed}',glb=str(glb),catalog='variant',asset_key=key,
                source_template_id=template['id']))
    result={'frozen_gate_sha256':digest(GATES),'checked_training_manifest_sha256':digest(PROTECTED),
            'cohorts':{'representative':'all 12 flight draws',
                       'activation_diagnostic':'activated subset under frozen sensor-only gate'},
            'assets':[{'scene':s,'seed':n,'glb':str(p),'asset_key':k} for s,n,p,k in assets],
            'flights':rows}
    path=HERE/'roster.json'
    if path.exists():
        assert json.loads(path.read_text())==result
    else:
        path.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
