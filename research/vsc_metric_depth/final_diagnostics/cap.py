#!/usr/bin/env python3
"""One accepted CNN metric factor per source exposure, persistent over batches."""
import json,sys,shutil,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent; MECH=HERE.parent/'mechanism';sys.path.insert(0,str(MECH))
from depth_sources import WORK,FOLLOW,Sources,evaluate,sha,TOOL,NATIVE

def build():
 s=(FOLLOW/'build/row30/solution.c').read_text();p='static int64_t md_stamp = -1;';assert s.count(p)==1
 s=s.replace(p,p+'''\nstatic int cap_anchor[4096];\n''')
 p='    double md_z=md_get(o.cid[0],o.x[0],o.y[0]);';assert s.count(p)==1
 s=s.replace(p,p+'''\n    if(cap_anchor[o.cid[0] & 4095] == o.cid[0]+1) md_z=0;''')
 start=s.index('static int feature_rows(');end=s.index('static int build_rows(',start);a=s[start:end]
 p='    *nrows += k0;';assert a.count(p)==1
 a=a.replace(p,p+'''\n    if(md_z>0 && !g_dx) cap_anchor[o.cid[0] & 4095]=o.cid[0]+1;''')
 s=s[:start]+a+s[end:];out=HERE/'cap_build';out.mkdir(exist_ok=True);(out/'solution.c').write_text(s);shutil.copyfile(FOLLOW/'build/row30/CMakeLists.txt',out/'CMakeLists.txt')
 subprocess.run(['cmake','-S',out,'-B',out/'out',f'-DCMAKE_TOOLCHAIN_FILE={TOOL}',f'-DVIOBENCH_NATIVE_DIR={NATIVE}','-DCMAKE_C_FLAGS=-DMETRIC_DEPTH_MODE=3 -DMETRIC_DEPTH_SIGMA=0.30'],check=True);subprocess.run(['cmake','--build',out/'out','-j1'],check=True)
 return out/'out/solution.wasm'
def main():
 module=build();gate=json.loads((WORK/'gates/confirmation_summary.json').read_text());hold=json.loads((MECH/'holdout/summary.json').read_text());ids={'s3v3va-wa-9300433','s3v3va-fo-9300481','vsc-depth-val-wa-711-07','vsc-depth-val-wa-712-10'};rows=[r for r in gate['flights']+hold['flights'] if r['episode'] in ids];result=[]
 for r in rows:
  eid=r['episode'];fresh=eid.startswith('vsc-');archive=MECH/'holdout/generated/ep'/f'{eid}.zip' if fresh else Path(r['cohort']['path']);cache=MECH/'holdout/cache'/f'{eid}.npz' if fresh else WORK/'confirmation/cache'/f'{eid}.npz';variants={'cap':module};arms={'cap':('cap','cnn')}
  rec=evaluate(archive,cache,variants,{'cap':sha(module)},arms=arms,cache_adapter=lambda c:Sources(c,116),output_dir=HERE/'cap_runs')
  result.append({'episode':eid,'cap':rec['scores']['cap'],'comparison':r['scores']});(HERE/'cap_results.json').write_text(json.dumps(result,indent=2)+'\n');print(eid,result[-1]['cap'],flush=True)
if __name__=='__main__':main()
