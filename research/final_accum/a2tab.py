import json,statistics as s,numpy as np
from sumry import load,M
arms=[('off','a2off'),('0.25x','a2damp'),('0.5x','a2half'),('1.0x','ref')]
D={a:load(n)[0] for a,n in arms}
ids=sorted(D['1.0x'])
with open('a2_ablation.tsv','w') as f:
    f.write('flight\tenv\t'+'\t'.join(f'ate_{a}' for a,_ in arms)+'\n')
    for i in ids: f.write(i+'\t'+M[i]+'\t'+'\t'.join('%.5f'%D[a][i]['ate'] for a,_ in arms)+'\n')
print('arm\tenv\tmean\tmedian\tp90')
for a,_ in arms:
    for e in ('room','forest','warehouse','all'):
        v=[D[a][i]['ate'] for i in ids if e=='all' or M[i]==e]
        print(f'{a}\t{e}\t{np.mean(v):.3f}\t{np.median(v):.3f}\t{np.percentile(v,90):.3f}')
