#!/usr/bin/env python3
"""Capture one candidate depth factor per processing frame on its real prior."""
import json, sys, subprocess, shutil
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
MECH=HERE.parent/'mechanism'
sys.path.insert(0,str(MECH))
from depth_sources import WORK,FOLLOW,Sources,TOOL,NATIVE,sha
from playback import SensorEpisode
from cache import DepthCache
from transport import playback
from viobench.tools.runner.engine import Engine
from viobench.tools.runner.sandbox import Sandbox

def build():
 s=(FOLLOW/'build/row30/solution.c').read_text()
 p='static int D = CORE;'
 assert s.count(p)==1
 s=s.replace(p,p+'''
static double diag_buf[8000]; static int diag_valid;
__attribute__((export_name("diag_read"))) double *diag_read(void) {return diag_buf;}
__attribute__((export_name("diag_valid"))) int diag_is_valid(void) {return diag_valid;}
__attribute__((export_name("diag_reset"))) void diag_reset(void) {diag_valid=0;}
''')
 p='    int nzc[6 * MAX_OBS], nnz = 0, seen[MAX_CLONES + 1] = {0};'
 at=s.index('static int feature_rows('); before=s[:at]; part=s[at:]
 assert part.count(p)==1
 part=part.replace(p,'''    if(md_z>0 && !g_dx && !diag_valid) {
        int z=0; diag_buf[z++]=m; diag_buf[z++]=D; diag_buf[z++]=frame_no;
        diag_buf[z++]=o.cid[0]; diag_buf[z++]=o.n; diag_buf[z++]=o.x[0]*fx+cx; diag_buf[z++]=o.y[0]*fy+cy;
        diag_buf[z++]=md_z; diag_buf[z++]=PIXEL_STD/fx;
        for(int i=0;i<m;i++) for(int j=0;j<3;j++) diag_buf[z++]=Hf[i*3+j];
        for(int i=0;i<m;i++) for(int j=0;j<D;j++) diag_buf[z++]=Hx[i*MAXD+j];
        for(int i=0;i<m;i++) diag_buf[z++]=rr[i];
        for(int i=0;i<D;i++) for(int j=0;j<D;j++) diag_buf[z++]=Pm[i*MAXD+j];
        diag_valid=z;
    }
'''+p,1)
 s=before+part
 out=HERE/'build';out.mkdir(exist_ok=True);(out/'solution.c').write_text(s)
 shutil.copyfile(FOLLOW/'build/row30/CMakeLists.txt',out/'CMakeLists.txt')
 subprocess.run(['cmake','-S',out,'-B',out/'out',f'-DCMAKE_TOOLCHAIN_FILE={TOOL}',f'-DVIOBENCH_NATIVE_DIR={NATIVE}','-DCMAKE_C_FLAGS=-DMETRIC_DEPTH_MODE=3 -DMETRIC_DEPTH_SIGMA=0.30'],check=True)
 subprocess.run(['cmake','--build',out/'out','-j1'],check=True)
 return out/'out/solution.wasm'

def main():
 module=build(); gate=json.loads((WORK/'gates/confirmation_summary.json').read_text())
 hold=json.loads((MECH/'holdout/summary.json').read_text())
 known=[x for x in gate['flights'] if x['episode'] in ('s3v3va-wa-9300433','s3v3va-fo-9300481')]
 fresh=[x for x in hold['flights'] if x['geometry']['enabled'] and x['episode'] in ('vsc-depth-val-wa-711-07','vsc-depth-val-wa-712-10')]
 print('selected', [x['episode'] for x in known+fresh],flush=True)
 dest=HERE/'captures';dest.mkdir(exist_ok=True)
 for row in known+fresh:
  eid=row['episode']; isfresh=eid.startswith('vsc-')
  archive=(MECH/'holdout/generated'/f'{eid}.zip') if isfresh else Path(row['cohort']['path'])
  if not archive.exists():
   matches=list((MECH/'holdout/generated').rglob(eid+'.zip')); assert len(matches)==1,(eid,matches);archive=matches[0]
  cache=(MECH/'holdout/cache'/f'{eid}.npz') if isfresh else WORK/'confirmation/cache'/f'{eid}.npz'
  flight=SensorEpisode(archive,1200);guest=Sandbox(module,Engine(),log_dir=dest/eid)
  captures=[]; exp=guest.instance.exports(guest.store)
  def collect(i,t,step,guests):
   n=exp['diag_valid'](guest.store)
   if n:
    ptr=exp['diag_read'](guest.store);v=np.frombuffer(guest.memory.read(guest.store,ptr,ptr+8*n),dtype='<f8').copy(); captures.append(v)
    exp['diag_reset'](guest.store)
  playback(flight,{'cnn':guest},Sources(DepthCache(cache),116),{'cnn':'cnn'},collect)
  np.savez_compressed(dest/(eid+'.npz'),**{f'f{i:03d}':x for i,x in enumerate(captures)})
  print(eid,'factors',len(captures),'wasm',sha(module),flush=True)
if __name__=='__main__':main()
