import numpy as np,re,sys
src=open('/data/backups/rganapa/Sebastian/eecs116_projects/research/p0_forensics/analyze.py').read()
exec(src[src.index('def ate_of'):src.index('res={}')])
rng=np.random.default_rng(1);n=1200;ft=np.arange(n)*0.05
for name,gen in (('brownian',lambda:np.cumsum(rng.normal(size=(n,3)),0)),('linear+brownian',lambda:np.cumsum(rng.normal(size=(n,3)),0)+np.outer(ft,rng.normal(size=3))*0.2)):
    s=[kicks(gen(),ft)[1][-1] for _ in range(300)]
    print(name,np.percentile(s,[5,25,50,75,95]).round(2),'>0.6',np.mean(np.array(s)>0.6))
