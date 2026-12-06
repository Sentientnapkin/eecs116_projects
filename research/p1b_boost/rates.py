"""python rates.py NAME POOL : per-env trigger statistics from BST stderr lines in report/logs/*/stderr.txt (stats build)"""
import sys,glob,re,json,collections as C
n,pool=sys.argv[1:3]
G='/data/backups/rganapa/Sebastian/gen3'
ev={r['id']:r['setting_class'] for r in json.load(open(f'{G}/evals/fa_{n}__{pool}.json'))}
agg=C.defaultdict(lambda:C.Counter()); cnt=C.Counter()
for f in glob.glob(f'{G}/evals/fa_{n}/{pool}/*/*/report/logs/*/stderr.txt'):
    ep=f.split('/')[-5]; last=None
    for l in open(f,errors='ignore'):
        if l.startswith('BST'): last=l
    if not last or ep not in ev: continue
    d={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',last)}
    c=ev[ep]; cnt[c]+=1
    for k,v in d.items(): agg[c][k]+=v
for c in agg:
    a=agg[c]; nf=a['nf']
    print(c,cnt[c],'flights',nf,'frames',' '.join(f'{k}={a[k]/nf:.3f}' for k in ('on','trig','l20','l25','l30','l35','g1','g2','g3')))
