#!/usr/bin/env python3
from pathlib import Path
import hashlib,json,statistics as st
import numpy as np
R=Path('research/peak_schedule_20261129'); G=Path('/data/backups/rganapa/Sebastian/gen3/evals')
b=json.loads(Path('research/fuel_frontier_round3/summary.json').read_text()); b={x['id']:x for x in b['flights']};rows=[]
for p in sorted((R/'frames').glob('*.npz')):
 t=np.load(p)['tot']; x=b[p.stem]; rows.append({'id':p.stem,'frames':len(t),'baseline_peak':x['baseline_peak'],'baseline_peak_frame':x['baseline_peak_frame'],'candidate_peak':int(t.max()),'candidate_peak_frame':int(t.argmax())})
out={'source_sha256':hashlib.sha256(Path('eecs116_vio/agents/exp/r2-fuelexact/r2.c').read_bytes()).hexdigest(),'baseline_sha256':hashlib.sha256(Path('eecs116_vio/agents/exp/r2-fuelexact/r2-fuelexact.wasm').read_bytes()).hexdigest(),'candidate_sha256':hashlib.sha256((R/'reserve400.wasm').read_bytes()).hexdigest(),'six_flights':rows,'baseline_peak':max(x['baseline_peak'] for x in rows),'candidate_peak':max(x['candidate_peak'] for x in rows)}
paths=[G/'peak_schedule_r2_20261129__r4fuel_screen24.json',G/'peak_schedule_reserve400_20261129__r4fuel_screen24.json']
if all(p.exists() for p in paths):
 a,c=[{x['id']:x for x in json.loads(p.read_text())} for p in paths]; ids=sorted(a.keys() & c.keys()); valid=[i for i in ids if a[i].get('ate') is not None and c[i].get('ate') is not None]; ds=[c[i]['ate']-a[i]['ate'] for i in valid];out['screen']={'baseline_count':len(a),'candidate_count':len(c),'paired_valid':len(valid),'mean_delta':st.mean(ds) if ds else None,'scene_mean_delta':{n:st.mean([c[i]['ate']-a[i]['ate'] for i in valid if i.startswith('s3v3va-'+p+'-')]) for n,p in [('forest','fo'),('room','ro'),('warehouse','wa')]},'baseline_peak':max(x.get('peak') or 0 for x in a.values()),'candidate_peak':max(x.get('peak') or 0 for x in c.values()),'rows':[{'id':i,'baseline_ate':a[i].get('ate'),'candidate_ate':c[i].get('ate'),'baseline_peak':a[i].get('peak'),'candidate_peak':c[i].get('peak')} for i in ids]}
(R/'summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='six_flights'},indent=2))
