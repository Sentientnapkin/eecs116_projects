#!/usr/bin/env python3
import sys,os,json,subprocess,hashlib
from pathlib import Path
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects'); B=ROOT/'research/high_accuracy_oracle_bundle'; H=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'research/stage2_translation_full/high_compute_audit/relative_translation_oracle/fixed_schedule')); import run_fixed_schedule as fix
sys.path.insert(0,str(B)); import run as bundle
s=(B/'source.c').read_text()
needle='static void propagate(const double *row) {'
s=s.replace(needle,'static double audit_G[9]={1,0,0,0,1,0,0,0,1};\n'+needle)
needle='    exp_so3(wdt, dR);\n    m3vec(R, a, Ra);'
s=s.replace(needle,'    exp_so3(wdt, dR);\n    { double tmpG[9]; m3mul(audit_G,dR,tmpG); memcpy(audit_G,tmpG,sizeof audit_G); }\n    m3vec(R, a, Ra);')
needle='            or_gt(kc, Rc, pc, 0, 0, 0);'
ins='''            or_gt(kc, Rc, pc, 0, 0, 0);
            fprintf(stderr,"AUD %d %d %.9g",or_k,kc,t);
            for(int q=0;q<9;q++) fprintf(stderr," %.12g",Rc[q]);
            for(int q=0;q<9;q++) fprintf(stderr," %.12g",Rt[q]);
            for(int q=0;q<9;q++) fprintf(stderr," %.12g",clones[c].R[q]);
            for(int q=0;q<9;q++) fprintf(stderr," %.12g",R[q]);
            for(int q=0;q<9;q++) fprintf(stderr," %.12g",audit_G[q]);
            for(int q=0;q<3;q++) fprintf(stderr," %.12g",bg[q]);
            fprintf(stderr,"\\n");
            memset(audit_G,0,sizeof audit_G); audit_G[0]=audit_G[4]=audit_G[8]=1;
'''
assert s.count(needle)==1 and s.count('tmpG[9]')==1
s=s.replace(needle,ins); (H/'source.c').write_text(s); (H/'CMakeLists.template').write_bytes((B/'CMakeLists.template').read_bytes())
fix.HERE=H;fix.SOURCE=H/'source.c'
rec=fix.build('audit',fix.ARMS['fixed_perfect_rt'])
status=json.loads((B/'status.json').read_text()); ids=[]
for cohort in ('screen','confirm'):
 for scene in ('fo','ro','wa'):
  ids.append((cohort,next(x for x in status['cohorts'][cohort]['ids'] if f'-{scene}-' in x)))
(H/'manifest.json').write_text(json.dumps({'episodes':ids,'binary':rec},indent=2)+'\n')
for cohort,ep in ids:
 archive=Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/strong/pools')/cohort/(ep+'.zip')
 row=bundle.one(archive,Path(rec['wasm_path']),H/'runs'/cohort,'translation')
 print(ep,row['ate_full'],flush=True)
