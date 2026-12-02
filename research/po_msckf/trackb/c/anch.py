import glob,re,numpy as np,json
G='/data/backups/rganapa/Sebastian/gen3/evals/po_m1obs/pool91/'
rows=[]
for d in glob.glob(G+'*/report/logs/*/stderr.txt')+glob.glob(G+'*/*/report/logs/*/stderr.txt'):
    pass
import os
for p in glob.glob(G+'**/stderr.txt',recursive=True):
    fid=re.search(r'(s3v3va-\w+-\w+)',p).group(1); a=None
    for l in open(p):
        if l.startswith('MH anchor'): t=l.split(); a=(float(t[5]),float(t[7]),float(t[9]),int(t[11]))
    rows.append((fid,)+(a if a else (None,)*4))
json.dump(rows,open('/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf/trackb/c/anchors.json','w'))
for g in ('-fo-','-ro-','-wa-'):
    v=[r for r in rows if g in r[0] and r[1] is not None]
    print(g,len(v),'frac med %.2f prom med %.2f'%(np.median([r[1] for r in v]),np.median([r[2] for r in v])), 'frac>=.7&prom>=1.3:',sum(r[1]>=.7 and r[2]>=1.3 for r in v),'; frac>=.6:',sum(r[1]>=.6 for r in v),'prom>=2:',sum(r[2]>=2 for r in v))
