#!/usr/bin/env python3
"""Read saved gates and process liveness without loading images or activating agents."""
import json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
LIVE=ROOT.parent/'gen3/research/round4_20261127'

def load(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return None

def alive(pid):
    try:
        stat=Path(f'/proc/{int(pid)}/stat').read_text().split()
        return stat[2]!='Z'
    except (OSError,ValueError,TypeError):return False

def main():
    out={}
    locations={'accuracy':ROOT/'research/round4_20261127/accuracy','fuel':LIVE/'fuel','cheap':LIVE/'cheap','cheap_rotation':LIVE/'cheap_rotation','strong_oracles':LIVE/'strong','learned_fusion':LIVE/'learned'}
    for name,p in locations.items():
        state=load(p/'status.json') or load(p/'screen_result.json') or {}
        item={'workspace':str(p),'state':state,'done_marker':(p/'DONE').exists() or (p/'COMPLETE').exists()}
        pid=state.get('pid')
        if pid is None:
            for f in ('PID','pid'):
                try:pid=int((p/f).read_text().strip());break
                except (OSError,ValueError):pass
        item.update(pid=pid,process_alive=alive(pid) if pid else None)
        if state.get('status')=='running' and pid and not item['process_alive']:item['warning']='Saved running status has a dead PID; inspect launcher and do not infer background progress.'
        out[name]=item
    out['shared_controls']={name:load(LIVE/(name+'.json')) and 'present' for name in ('zero_control','reintegration_controls','panel_scene_audit')}
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
