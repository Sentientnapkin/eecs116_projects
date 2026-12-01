#!/usr/bin/env python3
import glob,json,statistics as s
from pathlib import Path
H=Path(__file__).resolve().parent
rows=[json.loads(Path(x).read_text()) for x in glob.glob(str(H/'factor_runs/*/result.json'))]
for label,subset in [('all',rows),('without_warehouse',[r for r in rows if '9300313' not in r['flight']])]:
 if not subset:continue
 off=[r['arms']['off']['ate_full_m'] for r in subset];net=[r['arms']['cnn']['ate_full_m'] for r in subset]
 print(label,'n',len(subset),'mean',s.mean(off),s.mean(net),'median',s.median(off),s.median(net),'paired improved',sum(b<a for a,b in zip(off,net)),'accepted',sum(r['arms']['cnn']['status_counts']['2'] for r in subset),'missing',sum(r['arms']['cnn']['status_counts']['4'] for r in subset))
