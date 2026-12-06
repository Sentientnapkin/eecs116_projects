import json,sys,numpy as np
G='/data/backups/rganapa/Sebastian/gen3/evals/'
def load(n,p='val90'):
    r=json.load(open(G+f'su_{n}__{p}.json'));return {x['id']:x for x in r}
base=load(sys.argv[1]);p=sys.argv[2] if len(sys.argv)>2 else 'val90'
base=load(sys.argv[1],p)
for n in sys.argv[3:]:
    try:d=load(n,p)
    except Exception as e:print(n,'missing');continue
    ids=[i for i in base if d.get(i,{}).get('ate') is not None and base[i]['ate'] is not None]
    out=[n,len(ids)]
    for env in(None,'room','forest','warehouse'):
        s=[i for i in ids if env is None or base[i]['setting_class']==env]
        a=np.array([d[i]['ate'] for i in s]);b=np.array([base[i]['ate'] for i in s])
        out.append('%s %.3f(%+.3f) med %.3f p90 %.2f'%(env or 'all',a.mean(),(a-b).mean(),np.median(a),np.percentile(a,90)) if env is None else '%s %.3f(%+.3f)'%(env[:2],a.mean(),(a-b).mean()))
    pk=max((d[i]['peak'] or 0) for i in ids);out.append('peak %.2fM'%(pk/1e6))
    dd=np.array([d[i]['ate']-base[i]['ate'] for i in ids]);out.append('se %.3f'%(dd.std()/np.sqrt(len(dd))))
    print(' | '.join(map(str,out)))
