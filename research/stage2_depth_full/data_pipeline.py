#!/usr/bin/env python3
"""Asset-disjoint staged depth labels, bounded metadata reads and render jobs."""
import argparse, fcntl, hashlib, importlib.util, json, os, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=Path('/data/backups/rganapa/Sebastian')
PILOT=HERE.parent/'stage2_depth_data'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def atomic(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');q.replace(p)

def metadata_json(p):
    with zipfile.ZipFile(p) as z:
        names=[n for n in z.namelist() if n.endswith('/episode.json') or n=='episode.json']
        if len(names)!=1:raise RuntimeError('ambiguous episode metadata')
        return json.loads(z.read(names[0]))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,default=HERE/'config.json')
    ap.add_argument('--stage',choices=('bootstrap','expanded','full'),required=True)
    ap.add_argument('--plan-only',action='store_true');a=ap.parse_args()
    cfg=json.loads(a.config.read_text());dc=cfg['data'];root=Path(cfg['output_dir'])
    cache=Path(cfg['cache_root']);meta=Path(cfg['metadata_dir']);data=Path(cfg['data_root'])
    for p in (root,meta,data):p.mkdir(parents=True,exist_ok=True)
    lock=(root/'data.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Completed stages are immutable. Rebuilding their membership metadata as
    # the shared translation cache grows would change only path provenance,
    # invalidate checkpoint hashes, and prevent an otherwise exact resume.
    completed=root/f'dataset_manifest_{a.stage}.json'
    if completed.is_file():
        prior=json.loads(completed.read_text())
        membership=root/f'membership_{a.stage}.json'
        if prior.get('stage')!=a.stage or prior.get('status') not in ('data_ready_subset','data_ready'):
            raise RuntimeError('existing stage manifest is not complete')
        if not membership.is_file() or sha(membership)!=prior.get('membership_sha256'):
            raise RuntimeError('frozen stage membership hash changed')
        splits=prior['splits'];tr=splits['train'];va=splits['val']
        if prior.get('test745_opened') is not False or prior.get('asset_disjoint') is not True:
            raise RuntimeError('completed stage lacks split-safety proof')
        if len({r['asset_key'] for r in va})!=8 or {r['asset_key'] for r in tr}&{r['asset_key'] for r in va}:
            raise RuntimeError('completed stage asset split changed')
        for row in tr+va:
            if sha(row['path'])!=row['sha256']:raise RuntimeError('completed shard hash mismatch: '+row['id'])
        q=Path(cfg['manifest_path']).with_suffix('.resume.tmp')
        q.write_bytes(completed.read_bytes());q.replace(cfg['manifest_path'])
        print(json.dumps({'stage':a.stage,'status':'reused_verified_immutable_stage','train':len(tr),'val':len(va)}),flush=True)
        return
    fixed=json.loads((PILOT/'manifest_v2.json').read_text())
    val=[dict(r,split='val',setting_class=r.get('setting_class',r.get('class'))) for r in fixed['val_membership']]
    heldout={r['asset_key'] for r in val}
    if len(heldout)!=8:raise RuntimeError('expected eight unique heldout assets')
    protected=set()
    for name in ('screen_manifest.json','confirm_manifest.json'):
        protected.update(r['id'] for r in json.loads((BASE/'gen3/research/round4_20261127/strong'/name).read_text()))
    roster=[json.loads(s) for s in (cache/'train_meta.jsonl').read_text().splitlines()]
    roster={r['id']:r for r in roster if r.get('split')=='train' and r['id'] not in protected and
            r['id'].startswith(('s3v3tr-','s3tr-')) and (cache/'train'/(r['id']+'.npz')).is_file()}
    aliases={}
    for r in fixed['train_membership']+val:
        raw=Path(r.get('asset_source','')).name
        if raw:aliases[raw]=r['asset_key']
    asset_cache={}
    def asset(ep):
        m=ep['meta'];raw=str(m.get('flight',{}).get('glb') or m.get('spawn',{}).get('scene') or '')
        raw=raw.removeprefix('conta:')
        if not raw:raise RuntimeError('no scene identity')
        if raw in aliases:return aliases[raw]
        if raw in asset_cache:return asset_cache[raw]
        p=Path(raw)
        if not p.is_file():p=BASE/'gen/conta'/raw
        if p.is_file():key='sha256:'+sha(p)
        elif len(raw)==40 and all(c in '0123456789abcdef' for c in raw.lower()):key='conta:'+raw.lower()
        else:raise RuntimeError('unresolved scene identity: '+raw)
        asset_cache[raw]=key;return key
    ledger_path=meta/'range_ledger.json';ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else {'bytes':0}
    fs=None
    sys.path.insert(0,str(HERE.parent/'round4_20261127/rotation_learning'))
    from r4_rotation_labels import RangeFile,make_metadata_zip
    def get_metadata(row,split,remote=True):
        nonlocal fs
        eid=row['id'];t=Path(cfg['translation_metadata_dir'])/split/(eid+'.metadata.zip')
        if t.is_file():return t
        p=meta/split/(eid+'.metadata.zip')
        if p.is_file():return p
        p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
        source=row.get('source_zip')
        if source and Path(source).is_file():make_metadata_zip(Path(source),tmp)
        else:
            if not remote:raise RuntimeError('full stage requires all translation metadata: '+eid)
            from huggingface_hub import HfFileSystem
            if fs is None:fs=HfFileSystem()
            hp='datasets/SentientNapkin/viobench-stage3/'+(row.get('path') or row['source_path'])
            info=fs.info(hp);expected=row.get('sha256') or row.get('archive_sha256')
            lfs=info.get('lfs');actual=lfs.get('sha256') if isinstance(lfs,dict) else getattr(lfs,'sha256',None)
            if expected and actual and expected!=actual:raise RuntimeError('HF source hash mismatch '+eid)
            def count(n):
                ledger['bytes']+=n;atomic(ledger_path,ledger)
                if ledger['bytes']>dc['max_remote_bytes']:raise RuntimeError('cumulative metadata range cap exceeded')
            rf=RangeFile(fs,hp,int(info['size']),dc['max_per_archive_bytes'],count)
            make_metadata_zip(rf,tmp)
        ep=metadata_json(tmp)
        if ep['name']!=eid:raise RuntimeError('metadata episode ID mismatch '+eid)
        tmp.replace(p);return p

    status_path=root/f'data_status_{a.stage}.json'
    status={'stage':a.stage,'status':'selecting','pid':os.getpid(),'processed':0,'test745_opened':False}
    def update(**v):status.update(v,updated_unix=time.time());atomic(status_path,status);atomic(root/'data_status.json',status)
    update()
    train=[];excluded=[];seen=set()
    # Preserve the audited bootstrap members at the beginning of every larger stage.
    ordered=[r['id'] for r in fixed['train_membership']]
    groups={c:sorted(k for k,v in roster.items() if v.get('setting_class')==c and k not in ordered)
            for c in ('forest','room','warehouse')}
    for i in range(max(map(len,groups.values()),default=0)):
        for g in groups.values():
            if i<len(g):ordered.append(g[i])
    target={'bootstrap':dc['expected_train_bootstrap'],'expanded':dc['expected_train_expanded'],'full':None}[a.stage]
    for eid in ordered:
        if eid in seen or eid not in roster:continue
        seen.add(eid);row=dict(roster[eid],split='train');p=get_metadata(row,'train',a.stage!='full')
        ep=metadata_json(p)
        if ep['name']!=eid:raise RuntimeError('episode name mismatch '+eid)
        key=asset(ep)
        if key in heldout:excluded.append(eid);continue
        row.update(asset_key=key,metadata=str(p),setting_class=row['setting_class']);train.append(row)
        if target and len(train)>=target:break
        if len(seen)%50==0:update(checked_train_metadata=len(seen),selected_train=len(train),excluded_assets=len(excluded))
    if target and len(train)!=target:raise RuntimeError('insufficient eligible TRAIN for '+a.stage)
    if a.stage=='full' and seen!=set(roster):raise RuntimeError('full stage did not audit every eligible TRAIN')
    for row in val:
        if row['id'] in protected:raise RuntimeError('protected validation flight in training-development recipe')
        p=get_metadata(row,'val');ep=metadata_json(p)
        if ep['name']!=row['id'] or asset(ep)!=row['asset_key']:raise RuntimeError('validation identity changed')
        row['metadata']=str(p)
    plan={'stage':a.stage,'train':train,'val':val,'excluded_heldout_asset_ids':excluded,
          'all_train_metadata_checked':a.stage=='full','protected_ids_excluded':True,'test745_opened':False}
    pp=root/f'membership_{a.stage}.json'
    if pp.exists():
        old=json.loads(pp.read_text())
        if [(r['id'],r['asset_key']) for r in old['train']] != [(r['id'],r['asset_key']) for r in train]:
            raise RuntimeError('frozen membership changed; version recipe instead of overwriting')
    atomic(pp,plan)
    if a.plan_only:print(json.dumps({'stage':a.stage,'train':len(train),'val':len(val),'heldout_assets':8}));return
    gate=cfg['capacity_gate'];budget=json.loads(subprocess.check_output([cfg['python'],gate,'list'],text=True))
    reservation=budget['reservations'].get(cfg['reservation_name'],{})
    if int(reservation.get('bytes',0))<cfg['reservation_bytes']:raise RuntimeError('supervisor capacity reservation missing')
    known_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='5',CUDAARCHS='90',CONTA_CACHE=str(BASE/'gen/conta'),
        HYPERLUX_CACHE_DIR=str(HERE.parent/'stage1_20261128/s1depthbuilds/cache'),XDG_CACHE_HOME=str(BASE/'gen/xdg'),
        HF_HOME=str(BASE/'hf'),OMP_NUM_THREADS='2',PATH=str(BASE/'venv-sim11/bin')+':'+env.get('PATH',''))
    splits={}
    update(status='rendering',target_train=len(train),target_val=len(val))
    with open(dc['gpu_lock'],'a+') as gpu:
        while True:
            if (root/'STOP').exists():raise InterruptedError('STOP requested')
            try:fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:time.sleep(15);continue
            line=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            state=next([int(x.strip()) for x in l.split(',')] for l in line.splitlines() if int(l.split(',')[0])==5)
            if state[1]<5000 and state[2]<15:break
            fcntl.flock(gpu,fcntl.LOCK_UN);time.sleep(30)
        for split,rows in [('train',train),('val',val)]:
            splits[split]=[]
            for row in rows:
                while (root/'PAUSE').exists():
                    if (root/'STOP').exists():raise InterruptedError('STOP during pause')
                    time.sleep(10)
                if (root/'STOP').exists():raise InterruptedError('STOP requested')
                eid=row['id'];folder=data/split;folder.mkdir(parents=True,exist_ok=True)
                found=None
                for folder_try in (folder,PILOT/'out'):
                    npz=folder_try/(eid+'.npz');rp=folder_try/(eid+'.json')
                    if npz.is_file() and rp.is_file():
                        receipt=json.loads(rp.read_text())
                        if sha(npz)==receipt.get('label_sha256') and receipt.get('split')==split:
                            found=(npz,receipt);break
                if found is None:
                    if known_bytes+20_000_000>dc['max_materialized_bytes']:raise RuntimeError('depth disk cap would be exceeded')
                    req=root/'render_request.json';atomic(req,{'row':row,'metadata':row['metadata'],'out':str(folder)})
                    with (root/f'render_{a.stage}.log').open('ab') as log:
                        subprocess.run([str(BASE/'venv-sim11/bin/python'),'-u',str(HERE/'render_worker.py'),'--request',str(req)],
                            env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
                    npz=folder/(eid+'.npz');receipt=json.loads((folder/(eid+'.json')).read_text());found=(npz,receipt)
                    known_bytes+=npz.stat().st_size
                npz,receipt=found
                with np.load(npz,allow_pickle=False) as z:
                    if z['depth'].shape!=(20,96,128) or z['rgb'].shape!=(20,96,128):raise RuntimeError('depth shard shape')
                    if z['K'].shape!=(3,3) or not np.all(np.isfinite(z['depth'][z['valid']])):raise RuntimeError('invalid calibration/depth')
                splits[split].append({'id':eid,'path':str(npz.resolve()),'sha256':sha(npz),'asset_key':row['asset_key'],
                    'class':row['setting_class'],'count':20,'frames':20,'receipt_path':str(npz.with_suffix('.json'))})
                update(processed=status['processed']+1,current_id=eid,metadata_range_bytes=ledger['bytes'])
    m={'stage':a.stage,'status':'data_ready' if a.stage=='full' else 'data_ready_subset','splits':splits,
       'asset_disjoint':True,'frames_per_flight':20,'built_subset':a.stage!='full','test745_opened':False,
       'asset_exclusion_audit':{'protected_ids_excluded':True,'all_train_metadata_checked':a.stage=='full',
          'excluded_heldout_asset_count':len(excluded),'all_train_cache_roster_count':len(roster)},
       'supervision':'metric optical Z at exposure midpoint; inputs cached blurred grayscale',
       'membership_sha256':sha(pp),'data_pipeline_sha256':sha(__file__)}
    atomic(root/f'dataset_manifest_{a.stage}.json',m);atomic(cfg['manifest_path'],m)
    update(status=m['status'],train_count=len(train),val_count=len(val))
    print(json.dumps({'stage':a.stage,'train':len(train),'val':len(val),'status':m['status']}),flush=True)

if __name__=='__main__':main()
