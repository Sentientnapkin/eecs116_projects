from pathlib import Path
import json, statistics, hashlib
R=Path(__file__).resolve().parent
G=Path('/data/backups/rganapa/Sebastian/gen3')
a=json.loads((G/'evals/r4_cheap_base__r4cheap_screen.json').read_text())
b=json.loads((G/'evals/cheapfrontier3_rank2__rank2_screen.json').read_text())
a={x['id']:x for x in a};b={x['id']:x for x in b}
manifest=json.loads((R/'screen_manifest.json').read_text());ids=[x['id'] for x in manifest]
rows=[]
for i in ids:
 x=a[i]; y=b[i]; rows.append({'id':i,'baseline_ate':x['ate'],'candidate_ate':y['ate'],'baseline_peak':x['peak'],'candidate_peak':y['peak']})
ok=[x for x in rows if x['baseline_ate'] is not None and x['candidate_ate'] is not None]
scene={}
for name,prefix in [('room','ro'),('warehouse','wa'),('forest','fo')]:
 s=[x for x in ok if x['id'].startswith('s3v3va-'+prefix+'-')]
 scene[name]={'n':len(s),'baseline_mean':statistics.mean(x['baseline_ate'] for x in s),'candidate_mean':statistics.mean(x['candidate_ate'] for x in s),'delta':statistics.mean(x['candidate_ate']-x['baseline_ate'] for x in s)}
result={'candidate':'rank endpoint displacement, top 2 per batch','candidate_sha256':hashlib.sha256((R/'build/solution.wasm').read_bytes()).hexdigest(),'n':len(ids),'valid_pairs':len(ok),'baseline_failures':sum(x['baseline_ate'] is None for x in rows),'candidate_failures':sum(x['candidate_ate'] is None for x in rows),'baseline_mean':statistics.mean(x['baseline_ate'] for x in ok),'candidate_mean':statistics.mean(x['candidate_ate'] for x in ok),'mean_delta':statistics.mean(x['candidate_ate']-x['baseline_ate'] for x in ok),'baseline_peak':max(x['baseline_peak'] or 0 for x in rows),'candidate_peak':max(x['candidate_peak'] or 0 for x in rows),'scene':scene,'rows':rows}
result['screen_pass']=len(ok)==24 and result['candidate_failures']==0 and result['candidate_peak']<=1200000 and result['candidate_mean']<=1.1 and max(s['delta'] for s in scene.values())<=.1
(R/'screen_result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
