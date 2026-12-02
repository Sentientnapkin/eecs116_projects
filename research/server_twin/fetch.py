import os,json,sys
from huggingface_hub import hf_hub_download
M=json.load(open('twin_members.json'))
T='/data/backups/rganapa/Sebastian/gen3/twin/twin120.txt'
path={l.split('\t')[1]:l.split('\t')[2].strip()[3:] for l in open(T)}
Z='/data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin/zips';os.makedirs(Z,exist_ok=True)
V='/data/backups/rganapa/Sebastian/gen3/pools/val749/';L='/data/backups/rganapa/Sebastian/gen3/twin/zips/raw/'
ids=sorted(set(M['twin24'])|{i for l in M['twin72'] for i in l})
for i in ids:
    t=f'{Z}/{i}.zip'
    if os.path.exists(t): continue
    p=path[i]
    assert 'raw/test' not in p
    if os.path.exists(V+i+'.zip'): os.symlink(os.path.realpath(V+i+'.zip'),t);continue
    q=hf_hub_download('SentientNapkin/viobench-stage3',p,repo_type='dataset',local_dir=Z+'/.dl');os.replace(q,t)
for pool,ids2 in(('server_twin_24',M['twin24']),('server_twin_72',[i for l in M['twin72'] for i in l])):
    os.makedirs('pools/'+pool,exist_ok=True)
    for i in ids2:
        d=f'pools/{pool}/{i}.zip'
        if not os.path.lexists(d): os.symlink(f'{Z}/{i}.zip',d)
print('ok',len(ids))
