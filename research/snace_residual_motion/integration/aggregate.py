#!/usr/bin/env python3
import io,json,zipfile,glob
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[2]; rows=[];env={}
for split in ('original24','cal24'):
 for x in json.loads((R/f'research/stage2_translation_512_evaluation/artifacts/512/records/{split}_records.json').read_text()):env[x['id']]=x['setting_class']
for f in glob.glob(str(H/'factor_runs/*/result.json')):
 r=json.loads(Path(f).read_text());id=r['flight']
 with zipfile.ZipFile(R.parent/'gen3/out/keep'/f'{id}.zip') as z:meta=json.loads(z.read(f'{id}/episode.json'))['meta']['flight']
 rows.append({'flight':id,'asset':meta['catalog']+':'+meta['scene'],'environment':env[id],'off':r['arms']['off']['ate_full_m'],'cnn':r['arms']['cnn']['ate_full_m'],'events':r['arms']['cnn']['events'],'status_counts':r['arms']['cnn']['status_counts']})
def stats(a):
 if not a:return None
 x=np.array([r['off'] for r in a]);y=np.array([r['cnn'] for r in a]);assets=sorted(set(r['asset'] for r in a));rng=np.random.default_rng(74);means=[]
 for _ in range(5000):
  selected=rng.choice(assets,len(assets),replace=True);inds=[i for asset in selected for i,r in enumerate(a) if r['asset']==asset];means.append(np.mean((y-x)[inds]))
 return {'flights':len(a),'assets':len(assets),'off_mean':float(x.mean()),'cnn_mean':float(y.mean()),'off_median':float(np.median(x)),'cnn_median':float(np.median(y)),'off_p90':float(np.percentile(x,90)),'cnn_p90':float(np.percentile(y,90)),'improved_count':int(np.sum(y<x)),'mean_difference_asset_bootstrap_95ci':np.percentile(means,[2.5,97.5]).tolist(),'accepted':sum(r['status_counts']['2'] for r in a),'missing':sum(r['status_counts']['4'] for r in a)}
out={'description':'cached epoch74 host factor on fixed K5 grid, not closed-loop inference; asset bootstrap paired difference CNN minus off','all':stats(rows),'without_warehouse':stats([r for r in rows if '9300313' not in r['flight']]),'environments':{e:stats([r for r in rows if r['environment']==e]) for e in sorted(set(r['environment'] for r in rows))},'rows':rows};(H/'factor_summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))
