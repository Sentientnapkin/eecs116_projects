#!/usr/bin/env python3
"""Conservative raster interior heuristic, evaluated on four frozen development flights."""
import sys,json
from pathlib import Path
import numpy as np, cv2
HERE=Path(__file__).resolve().parent; MECH=HERE.parent/'mechanism'
sys.path.insert(0,str(MECH))
from depth_sources import WORK,FOLLOW,Sources,evaluate,sha
class Interior(Sources):
 def __init__(self,cache,seed):
  super().__init__(cache,seed); self.coverage=[]
 def get(self,timestamp,mode):
  if mode!='interior':return super().get(timestamp,mode)
  z=super().get(timestamp,'exact')
  if z is None:return None
  valid=(z>.1)&(z<100)
  kernel=np.ones((3,3),np.uint8)
  hi=cv2.dilate(np.where(valid,np.log(np.maximum(z,.001)),100).astype('float32'),kernel)
  lo=cv2.erode(np.where(valid,np.log(np.maximum(z,.001)),-100).astype('float32'),kernel)
  mask=(hi-lo<.10)&valid
  self.coverage.append(float(mask.mean()))
  return np.where(mask,z,0).astype('float32')
def main():
 gate=json.loads((WORK/'gates/confirmation_summary.json').read_text());hold=json.loads((MECH/'holdout/summary.json').read_text())
 ids={'s3v3va-wa-9300433','s3v3va-fo-9300481','vsc-depth-val-wa-711-07','vsc-depth-val-wa-712-10'}
 rows=[r for r in gate['flights']+hold['flights'] if r['episode'] in ids]
 module=FOLLOW/'build/row30/out/solution.wasm';variants={'row30':module};hashes={'row30':sha(module)}; arms={'interior':('row30','interior')}
 results=[]
 for r in rows:
  eid=r['episode'];fresh=eid.startswith('vsc-');archive=MECH/'holdout/generated/ep'/f'{eid}.zip' if fresh else Path(r['cohort']['path']);cache=MECH/'holdout/cache'/f'{eid}.npz' if fresh else WORK/'confirmation/cache'/f'{eid}.npz'
  adapters=[]
  def factory(c):
   v=Interior(c,116);adapters.append(v);return v
  rec=evaluate(archive,cache,variants,hashes,arms=arms,cache_adapter=factory,output_dir=HERE/'interior_runs')
  results.append({'episode':eid,'interior':rec['scores']['interior'],'comparison':r['scores'],'mean_map_coverage':float(np.mean(adapters[0].coverage)) if adapters and adapters[0].coverage else None})
  (HERE/'interior_results.json').write_text(json.dumps(results,indent=2)+'\n'); print(eid,results[-1]['interior'],flush=True)
if __name__=='__main__':main()
