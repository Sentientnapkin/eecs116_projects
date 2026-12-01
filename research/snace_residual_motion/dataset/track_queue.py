#!/usr/bin/env python3
"""Bounded resumable training replays; streams one archive per worker and deletes it."""
import argparse,concurrent.futures,hashlib,json,os,shutil,sys,tempfile,time
from pathlib import Path
import urllib.request
from urllib.parse import quote
H=Path(__file__).resolve().parent;ROOT=H.parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(H))
from research.single_model.run_variant import run_guest_fast
from export_tracks import export
p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int,default=768);a=p.parse_args();m=json.load(open(H/'manifest.json')); rows=[r for r in m['train'][:a.limit] if (H/'shards_v2/train'/f"{r['id']}.npz").exists()];rec=json.load(open(H.parents[1]/'stage2_translation_full/metadata_join_receipt.json'))['records']
def one(row):
 fid=row['id'];dest=H/'track_shards_v2/train'/f'{fid}.npz'
 if dest.exists():return fid,'cached'
 work=H/'track_staging'/fid;work.mkdir(parents=True,exist_ok=True);arc=work/f'{fid}.zip'
 try:
  if not arc.exists():
   url='https://huggingface.co/datasets/SentientNapkin/viobench-stage3/resolve/main/'+quote(row['path']); tokenfile=Path.home()/'.cache/huggingface/token'; token=tokenfile.read_text().strip() if tokenfile.exists() else ''; headers={'Authorization':f'Bearer {token}'} if token else {}
   tmp=arc.with_suffix('.part');h=hashlib.sha256()
   with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=120) as response:
    with tmp.open('wb') as f:
     while b:=response.read(4*1024*1024):f.write(b);h.update(b)
   expected=rec[fid].get('expected_sha256');
   if expected and h.hexdigest()!=expected:raise ValueError('archive digest mismatch')
   tmp.rename(arc)
  score=run_guest_fast(H/'track_src/out/solution.wasm',work,work/'runs',workers=1,name='capture')
  result=json.loads(score.read_text())['rows'][0]
  if not result.get('completed') or result.get('failure') or result.get('filled_full',0):raise RuntimeError(str(result))
  log=next((score.parent/fid/'report/logs').glob('*/stderr.txt'))
  export(log,H/'shards_v2/train'/f'{fid}.npz',dest)
  return fid,'ok'
 except Exception as e:return fid,f'ERROR {type(e).__name__}: {e}'
 finally:
  shutil.rmtree(work,ignore_errors=True)
if __name__=='__main__':
 print(json.dumps({'pid':os.getpid(),'workers':a.workers,'limit':a.limit,'start':time.time()}),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  futures=[pool.submit(one,r) for r in rows]
  for n,f in enumerate(concurrent.futures.as_completed(futures),1):
   fid,status=f.result();print(json.dumps({'done':n,'total':len(rows),'id':fid,'status':status,'time':time.time()}),flush=True)
