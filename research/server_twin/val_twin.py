import json,glob,os,math,statistics as st
G='/data/backups/rganapa/Sebastian/gen3/evals/'
V='/data/backups/rganapa/Sebastian/eecs116_projects/eecs116_vio/stage3/'
M=json.load(open(V+'twin/match_table.json'));T24=M['twin24'];T120=M['twin120']
def srv(i):
    d=json.load(open(V+f'server/{i}.json'));return [e['metrics']['ate_rmse'] for e in d['results']['episodes']]
def corr(a,b):
    ma,mb=st.mean(a),st.mean(b);return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
def rank(a):
    o=sorted(range(len(a)),key=lambda i:a[i]);r=[0]*len(a)
    for k,i in enumerate(o):r[i]=k
    return r
subs={'auto727':'6e22a9534ea7f068','F_sp10':'9c2e2e91a42ba75d','gslvlj':'41e08d67acd6a988'}
for n,i in subs.items():
    s=srv(i)
    if len(s)!=24:print(n,len(s));continue
    for pool,sel in(('twin24',lambda ev:[ev[t] for t in T24]),('twin72',lambda ev:[st.mean(ev[t] for t in l[:3]) for l in T120]),('twin120',lambda ev:[st.mean(ev[t] for t in l) for l in T120])):
        f=G+f'tw_{n}__{"twin24" if pool=="twin24" else "twin120"}.json'
        if not os.path.exists(f):continue
        ev={r['id']:r['ate'] for r in json.load(open(f)) if r['ate'] is not None}
        try:p=sel(ev)
        except KeyError as e:print(n,pool,'missing',e);continue
        ls=[math.log(x) for x in s];lp=[math.log(x) for x in p]
        print(f'{n:8s} {pool:8s} server mean {st.mean(s):.3f} twin mean {st.mean(p):.3f} ratio {st.mean(p)/st.mean(s):.2f} pearson {corr(s,p):.2f} logpearson {corr(ls,lp):.2f} spearman {corr(rank(s),rank(p)):.2f} top5 srv {st.mean(sorted(s)[-5:]):.2f} twin {st.mean(sorted(p)[-5:]):.2f}')
