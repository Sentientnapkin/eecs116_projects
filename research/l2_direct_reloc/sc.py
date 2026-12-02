import json,numpy as np
E=lambda n,r:{x['id']:x['ate'] for x in json.load(open(f'/data/backups/rganapa/Sebastian/gen3/evals/l2_{n}_r{r}__pool_room.json'))}
b=None
for n in ('rl0','rl95','rl98','rlnull'):
    try: d=[E(n,r) for r in range(3)]
    except Exception as e: print(n,'missing'); continue
    ids=sorted(d[0]); m=np.array([[x.get(i,np.nan) for i in ids] for x in d]); mm=m.mean(0)
    if n=='rl0': b=mm
    print(n,'room mean ATE per rep',np.round(np.nanmean(m,1),4),'3rep mean %.4f'%np.nanmean(mm),'delta vs rl0 %.4f'%(np.nanmean(mm-b)),'maxabs flight diff %.2e'%np.abs(mm-b).max(), 'n',len(ids),'nan',int(np.isnan(m).sum()))
