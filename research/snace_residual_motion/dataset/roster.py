from pathlib import Path
import json,zipfile,random,collections
H=Path(__file__).resolve().parent; P=H.parents[1]; root=Path('/data/backups/rganapa/Sebastian'); meta=P/'stage2_translation_full/metadata'; x=json.load(open(P/'stage2_translation_full/metadata_join_receipt.json'))['records']; manifest=root/'gen3/research/round4_20261127/strong'
protected={r['id'] for name in ('confirm_manifest.json','screen_manifest.json') for r in json.load(open(manifest/name))}
def asset(fid,split):
 p=meta/split/f'{fid}.metadata.zip'
 try:
  with zipfile.ZipFile(p) as z: j=json.loads(z.read(f'{fid}/episode.json'))
  a=j['meta']['flight'];return str(a['catalog'])+':'+str(a.get('scene_variant') or a.get('scene'))
 except Exception:return None
ban={a for id in protected if (a:=asset(id,'val'))}
train=[];val=[]
for id,r in x.items():
 split='train' if id.startswith(('s3tr-','s3v3tr-')) else 'val'
 if split=='val' and not (root/'gen3/out/keep'/f'{id}.zip').exists():continue
 if id in protected:continue
 a=asset(id,split)
 if not a or a in ban: continue
 row={'id':id,'asset':a,'environment':r['setting_class'],'path':r.get('path','')}
 (train if split=='train' else val).append(row)
# Select held-out development assets before selecting training flights.
rng=random.Random(6501);rng.shuffle(val); chosen=[]; assets=set()
for r in val:
 if r['asset'] not in assets: chosen.append(r); assets.add(r['asset'])
 if len(chosen)==24: break
train=[r for r in train if r['asset'] not in assets];rng.shuffle(train)
buckets=collections.defaultdict(list)
for r in train:buckets[r['environment']].append(r)
train=[]
while len(train)<768 and any(buckets.values()):
 for k in sorted(buckets):
  if buckets[k] and len(train)<768:train.append(buckets[k].pop())
assert len(train)==768 and len(chosen)>0 and not ({r['asset'] for r in train}&assets)
out={'schema':'residual-roster-v1','seed':6501,'train':train,'val':chosen,'excluded_protected_ids':sorted(protected),'excluded_protected_assets':sorted(ban),'note':'Selection precedes fitting; train and validation disjoint by actual catalog and scene variant.'}
(H/'manifest.json').write_text(json.dumps(out,indent=2)+'\n')
print('train',len(train),'val',len(chosen),'assets',len({r['asset'] for r in train}),len(assets),'protected assets',len(ban))
