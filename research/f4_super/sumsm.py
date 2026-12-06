import json,glob,numpy as np,sys
for tag in sys.argv[1:]:
    R=[json.load(open(f)) for f in sorted(glob.glob(f'res/sm_{tag}_*.json'))]
    print(tag,len(R))
    for k in ['ekf','smooth_newest','smooth_oldest']:
        print(' ',k,'ate %.3f mean %.3f end %.3f rot_mean %.2f rot_end %.2f'%tuple(np.mean([r[k][m] for r in R]) for m in ['ate','mean','end','rot_mean_deg','rot_end_deg']))
    print('  newest better on',sum(r['smooth_newest']['ate']<r['ekf']['ate'] for r in R),'/',len(R))
