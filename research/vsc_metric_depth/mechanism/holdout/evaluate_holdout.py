#!/usr/bin/env python3
"""Evaluate a frozen geometry policy on the newly generated meshes."""
import importlib.util
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from depth_sources import WORK, FOLLOW, Sources, evaluate, sha, summarize, write_json
from playback import SensorEpisode
from viobench.tools.runner.engine import Engine
from viobench.tools.runner.sandbox import Sandbox

spec=importlib.util.spec_from_file_location('frozen_geometry', WORK/'gates/run.py')
gate=importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

ARMS={'off':('row30','off'),'cnn':('row30','cnn'),'exact':('row30','exact'),
      'cnn_8x6':('row30','pool8'),'cheap_a2':('mech','off')}


def before_step(index, name, guest):
    if index==9 and name=='cheap_a2':
        guest.instance.exports(guest.store)['mech_ctl'](guest.store,3)


def make_decision(archive, module, dest):
    episode=SensorEpisode(archive,gate.GEOMETRY_FRAME+1)
    guest=Sandbox(module,Engine(),log_dir=dest/'gate')
    guest.init(episode.guest(guest.resolution))
    states=[]
    for i,t in enumerate(episode.times):
        pic=cv2.resize(episode.image(i),guest.resolution,interpolation=cv2.INTER_AREA)
        if pic.ndim==2:
            pic=np.repeat(pic[...,None],3,axis=2)
        packet,_=episode.window(i)
        states.append(guest.step(t,pic,packet).pose)
    return gate.geometry(episode,np.asarray(states)),episode.stamps


def evaluate_all(watch_minutes):
    roster=json.loads((HERE/'roster.json').read_text())
    assert sha(WORK/'gates/confirmation_summary.json')==roster['frozen_gate_sha256']
    cache_path=HERE/'cache'
    cache_path.mkdir(exist_ok=True)
    variant=FOLLOW/'build/row30/out/solution.wasm'
    modules={'row30':variant,'mech':HERE.parent/'build/interventions/out/solution.wasm'}
    hashes={name:sha(path) for name,path in modules.items()}
    results=[]
    pending=list(roster['flights'])
    deadline=time.monotonic()+watch_minutes*60
    while pending:
        row=next((r for r in pending if (HERE/'generated/ep'/f"{r['id']}.zip").is_file()),None)
        if row is None:
            if time.monotonic()>=deadline:
                raise TimeoutError(f'{len(pending)} frozen cohort archives still unavailable')
            time.sleep(10)
            continue
        pending.remove(row)
        eid=row['id']
        archive=HERE/'generated/ep'/f'{eid}.zip'
        dest=HERE/'runs'/eid
        dest.mkdir(parents=True,exist_ok=True)
        geo,stamps=make_decision(archive,variant,dest)
        cache=cache_path/f'{eid}.npz'
        if geo['enabled']:
            if not cache.exists() or not cache.with_suffix('.json').exists():
                subprocess.run([sys.executable,'-u',WORK/'provider/build_cache.py',
                                archive,cache,'--frames','41','--device','cuda'],check=True)
            result=evaluate(archive,cache,modules,hashes,arms=ARMS,
                            cache_adapter=lambda base: Sources(base,116),output_dir=HERE/'runs',
                            before_step=before_step)
        else:
            if not cache.exists():
                np.savez(cache,timestamps_ns=stamps)
            result=evaluate(archive,cache,modules,hashes,arms={'off':ARMS['off']},output_dir=HERE/'runs')
            result['scores'].update({mode:result['scores']['off'] for mode in ARMS if mode!='off'})
        result['geometry']=geo
        result['cohort']=row
        results.append(result)
        summarize(results,len(roster['flights']),arms=ARMS,output=HERE/'summary.json')
        active=[r for r in results if r['geometry']['enabled']]
        if active:
            summarize(active,len(active),arms=ARMS,output=HERE/'activation_diagnostic.json')
        print(f'{len(results)}/{len(roster["flights"])}',eid,geo,
              {k:round(v['ate_m'],4) for k,v in result['scores'].items()},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch-minutes',type=float,default=0.)
    args=parser.parse_args()
    with (HERE/'evaluation.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        result_path=HERE/'summary.json'
        if result_path.exists():
            prior=json.loads(result_path.read_text())
            if prior['completed']==prior['expected']:
                return
        evaluate_all(args.watch_minutes)


if __name__=='__main__':
    main()
