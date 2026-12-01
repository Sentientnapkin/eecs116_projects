"""Rosters: train384 (existing v3 roster) and train1500 (384 + balanced extras), asset-disjoint from val90/protected. val90 roster too."""
import json, hashlib, collections
D='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
sd=D+'snace_residual_motion/dataset/'
rec=json.load(open(D+'stage2_translation_full/metadata_join_receipt.json'))['records']
t384=json.load(open(sd+'train384_manifest.json')); prev=json.load(open(sd+'manifest.json')); v90=json.load(open(sd+'val90_manifest.json'))
bad_assets=set(t384['excluded_assets'])|set(prev['excluded_protected_assets'])|set(v90['excluded_confirm_rooms'])|{r['asset'] for r in prev['val']}|{r['asset'] for r in v90['val']}
bad_ids=set(prev['excluded_protected_ids'])|set(v90['excluded_confirm_ids'])|{r['id'] for r in prev['val']}|{r['id'] for r in v90['val']}
base=[r['id'] for r in t384['train']]
pool=collections.defaultdict(list)
for fid,r in rec.items():
    if r['split']!='train' or fid in bad_ids or fid in base or not r.get('expected_sha256'): continue
    k=r['roster_environment_keys']; asset=f"{k['catalog']}:{k.get('scene_variant') or k.get('scene')}"
    if asset in bad_assets: continue
    pool[r['setting_class']].append(fid)
extra=[]
for env in ('room','forest','warehouse'):
    rows=sorted(pool[env],key=lambda f:hashlib.sha256(f'probeac-1500:{f}'.encode()).digest())
    extra+=rows[:372]
allids=base+extra
def row(fid):
    r=rec.get(fid) or {}
    return dict(id=fid,path=r.get('path'),env=r.get('setting_class'))
byid={r['id']:r for r in t384['train']}
out={'train384':[dict(id=i,path=byid[i]['path'],env=byid[i]['environment']) for i in base],
     'train1500':[dict(id=i,path=byid[i]['path'] if i in byid else rec[i]['path'],env=byid[i]['environment'] if i in byid else rec[i]['setting_class']) for i in allids],
     'val90':[dict(id=r['id'],path=r['path'],env=r['environment']) for r in v90['val']]}
assert not ({r['id'] for r in out['train1500']}&bad_ids)
print({k:(len(v),collections.Counter(r['env'] for r in v)) for k,v in out.items()}, 'extra pool', {k:len(v) for k,v in pool.items()})
json.dump(out,open('roster.json','w'))
