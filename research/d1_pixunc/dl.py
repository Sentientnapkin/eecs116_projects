import json,hashlib,os,urllib.request,concurrent.futures as cf
from urllib.parse import quote
from pathlib import Path
D=Path('train_pool');D.mkdir(exist_ok=True)
tok=open('/home/rganapa/.cache/huggingface/token').read().strip()
rows=json.load(open('train192.json'))
def one(r):
    p=D/(r['id']+'.zip')
    if p.exists(): return 1
    u='https://huggingface.co/datasets/SentientNapkin/viobench-stage3/resolve/main/'+quote(r['path'])
    for a in range(3):
        try:
            h=hashlib.sha256();t=p.with_suffix('.part')
            with urllib.request.urlopen(urllib.request.Request(u,headers={'Authorization':'Bearer '+tok}),timeout=180) as s,t.open('wb') as f:
                while c:=s.read(1<<22): h.update(c);f.write(c)
            assert h.hexdigest()==r['sha256'];t.replace(p);return 1
        except Exception as e: print(r['id'],e,flush=True)
    return 0
with cf.ThreadPoolExecutor(4) as ex: print(sum(ex.map(one,rows)),len(rows))
