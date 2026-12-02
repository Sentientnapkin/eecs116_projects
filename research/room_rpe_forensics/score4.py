import json,numpy as np
G='/data/backups/rganapa/Sebastian/gen3/evals/'
grp=json.load(open('fate_groups.json'))
cfgs=[l.split()[0] for l in open('cfg4.txt') if l.strip()]
def rd(n): return {r['id']:r['ate'] for r in json.load(open(G+f'rf_{n}__pool_fd.json')) if r['ate'] is not None}
print('%-9s %6s %6s %6s %6s %6s | 3cc7 twins | 3cc7-seed 9302335'%('cfg','500bc','bffc','3cc7','tw9','v90r'))
for c in cfgs:
    try: reps=[rd(f'{c}_r{k}') for k in range(3)]
    except Exception: continue
    ids=set.intersection(*[set(r) for r in reps]);m={i:np.mean([r[i] for r in reps]) for i in ids}
    f=lambda g:np.mean([m[i] for i in ids if grp.get(i)==g])
    v=np.mean([m[i] for i in ids if i not in grp]);tw=np.mean([m[i] for i in ids if i in grp])
    print('%-9s %6.3f %6.3f %6.3f %6.3f %6.3f | %s'%(c,f('500bc'),f('bffc'),f('3cc7'),tw,v,' '.join('%.2f'%m[i] for i in sorted(ids) if grp.get(i)=='3cc7')))
