import json,sys,os,hashlib,numpy as np
from pathlib import Path
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
import wasmtime
from viobench.tools.runner import sandbox as S
from viobench.tools.runner.engine import Engine
from viobench.tools.datasets.sources import episodes
from viobench.tools.runner.sandbox import Limits
R=Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/fuel'); G=Path('/data/backups/rganapa/Sebastian/gen3')
base=Path('eecs116_vio/agents/exp/r2-fuelexact/r2-fuelexact.wasm')
prof=Path(sys.argv[1]) if len(sys.argv)>1 else G/'agents/anchors/builds/r4_fuel_nsprof/solution.wasm'
outpath=Path(sys.argv[2]) if len(sys.argv)>2 else R/'trajectory_gate.json'
maxf=int(os.environ.get('MAXF','400'))
pool=R/'panel6'; ids=(R/'profile_ids.txt').read_text().splitlines()
old=wasmtime.Linker.define_wasi; states={}
def define(linker):
 old(linker)
 def mark(*args): pass
 params=[wasmtime.ValType.i32()] if 'fullprof' in str(prof) else [wasmtime.ValType.i32(),wasmtime.ValType.i32()]
 linker.define_func('env','mark',wasmtime.FuncType(params,[]),mark)
wasmtime.Linker.define_wasi=define
oa=S.Sandbox._arm
def arm(self,fuel,wall): states['store']=self.store; oa(self,fuel,wall)
S.Sandbox._arm=arm
rows=[]
for ident in ids:
 ep=pool/(ident+'.zip'); seq=[]
 for wasm in (base,prof):
  e=next(iter(episodes([str(ep)]))); sb=S.Sandbox(str(wasm),Engine(),limits=Limits(),log_dir=str(R/'identity_tmp'))
  cfg,frames=e.adapt(sb.resolution); sb.init(cfg); traj=[]
  for n,(t,f,imu) in enumerate(e.steps(frames)):
   if n>=maxf: break
   x=sb.step(t,f,imu); traj.append(np.r_[x.pose,x.twist])
  seq.append(np.asarray(traj))
 ok=seq[0].shape==seq[1].shape and np.array_equal(seq[0],seq[1])
 rows.append({'id':ident,'frames':len(seq[0]),'exact_pose_twist_identity':bool(ok),'base_sha256':hashlib.sha256(seq[0].tobytes()).hexdigest(),'candidate_sha256':hashlib.sha256(seq[1].tobytes()).hexdigest(),'max_abs_delta':float(np.max(np.abs(seq[0]-seq[1]))) if seq[0].shape==seq[1].shape else None})
 print(rows[-1],flush=True)
out={'status':'pass' if all(x['exact_pose_twist_identity'] for x in rows) else 'fail','rows':rows}
(outpath.with_suffix('.json.tmp')).write_text(json.dumps(out,indent=2)+'\n');(outpath.with_suffix('.json.tmp')).replace(outpath)
