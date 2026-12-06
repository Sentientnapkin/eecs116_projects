#!/usr/bin/env python3
"""Matched lockstep local diagnostic; exact depth must be screened before CNN."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent; R=D.parents[2]
sys.path[:0]=[str(R/'research/depth_translation_playback'),str(R/'research/vsc_metric_depth/provider'),'/dev/shm/sebastian-vio/viobench']
from playback import SensorEpisode
from transport import playback
from cache import DepthCache
from viobench.tools.runner.engine import Engine
from viobench.tools.runner.sandbox import Sandbox

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('episode');p.add_argument('--depth',choices=['exact','cnn'],default='exact');a=p.parse_args()
 if a.depth=='cnn' and not (D/'exact_screen_passed.json').exists(): raise SystemExit('CNN requires documented exact screen decision')
 epname=a.episode; archive=R/'research/vsc_metric_depth/baseline/pool'/f'{epname}.zip'; cachepath=R/'research/vsc_metric_depth/provider/screen'/f'{epname}.npz'; out=D/'screen'/a.depth/epname;out.mkdir(parents=True,exist_ok=True)
 cache=DepthCache(cachepath);ep=SensorEpisode(archive,1200);assert np.array_equal(ep.stamps,cache.ts)
 arms={'off':(3,'off'),'seed':(1,a.depth),'weak':(2,a.depth),'row':(3,a.depth)};engine=Engine();guests={k:Sandbox(D/f'build-{m}/solution.wasm',engine,log_dir=out/k) for k,(m,_) in arms.items()};states={k:np.full((len(ep.stamps),13),np.nan) for k in arms};fuel={k:np.zeros(len(ep.stamps),np.int64) for k in arms}
 def collect(i,ts,s,gs):
  for k,v in s.items():states[k][i]=np.r_[v.pose,v.twist];fuel[k][i]=v.fuel
  if (i+1)%200==0: print(epname,a.depth,i+1,flush=True)
 playback(ep,guests,cache,{k:v[1] for k,v in arms.items()},collect)
 truth=ep.truth();scores={}
 for k in arms:
  valid=np.isfinite(states[k]).all(axis=1)
  if not valid.all():raise RuntimeError('nonfinite state '+k)
  scores[k]={'rmse_unaligned_m':float(np.sqrt(np.mean(np.sum((states[k][:,:3]-truth)**2,axis=1)))),'peak_fuel':int(fuel[k].max())}
 np.savez_compressed(out/'trajectories.npz',timestamps_ns=ep.stamps,truth=truth,**states,**{'fuel_'+k:v for k,v in fuel.items()})
 (out/'result.json').write_text(json.dumps({'episode':epname,'frames':len(ep.stamps),'depth':a.depth,'archive_sha256':sha(archive),'cache_sha256':sha(cachepath),'wasm_sha256':{k:sha(D/f'build-{v[0]}/solution.wasm') for k,v in arms.items()},'scores':scores,'scoring':'unaligned position RMSE; no ground truth read until playback completed; no inference/render fuel'},indent=2)+'\n')
 print(json.dumps(scores,indent=2),flush=True)
if __name__=='__main__':main()
