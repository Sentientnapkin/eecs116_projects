#!/usr/bin/env python3
"""Resumable allocated-byte inventory: explicit roots, no symlink following."""
import os, sys, json, sqlite3, time, traceback
from pathlib import Path

OUT=Path(__file__).resolve().parent
DB=OUT/'inventory.sqlite'
STATUS=OUT/'status.json'
ROOTS=[Path('/data/backups/rganapa/Sebastian')/x for x in ('gen','gen3','hf','tmp')]
ROOTS += [Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/stage1_20261128')]

# Classification only drives reporting. Unknown and mixed paths are conservatively
# included in the potential dataset total; no path names or file contents are read.
def category(path):
    p=path.lower()
    if any(x in p for x in ('/raw','/scene','/pool','/archive','/dataset','/hf/','/hub/','/xet/','supervision','label')):
        return 'dataset_or_supervision'
    if any(x in p for x in ('/cache','/tmp','/spool','/scratch')):
        return 'cache_or_temporary'
    if any(x in p for x in ('/eval','/run','/out','/logs','/build','/checkpoint','/model','/weights')):
        return 'experiment_output_or_weight'
    return 'unknown_conservatively_counted'

def atomic(obj):
    tmp=STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
    os.replace(tmp,STATUS)

def main():
    db=sqlite3.connect(DB)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS seen(dev INTEGER, ino INTEGER, bytes INTEGER, PRIMARY KEY(dev,ino))')
    db.execute('CREATE TABLE IF NOT EXISTS parts(path TEXT PRIMARY KEY, allocated INTEGER, files INTEGER, errors INTEGER, categories TEXT)')
    errors=[]
    for root in ROOTS:
        try: entries=list(os.scandir(root))
        except Exception as e:
            errors.append({'path':str(root),'error':repr(e)}); continue
        # Split large roots one level below their immediate children. This makes
        # datasets and private output trees independent resumable work units.
        parts=[]
        for ent in entries:
            p=Path(ent.path)
            try:
                if ent.is_dir(follow_symlinks=False):
                    with os.scandir(p) as it: children=list(it)
                    parts.extend(Path(c.path) for c in children)
                    if not children: parts.append(p)
                else: parts.append(p)
            except OSError: parts.append(p)
        for part in parts:
            key=str(part)
            if db.execute('SELECT 1 FROM parts WHERE path=?',(key,)).fetchone(): continue
            start=time.time(); alloc=files=errs=0; cats={}
            stack=[part]
            while stack:
                path=stack.pop()
                try:
                    st=os.stat(path,follow_symlinks=False)
                    mode=st.st_mode
                    if os.path.islink(path): continue
                    if not (os.path.isdir(path) or os.path.isfile(path)): continue
                    if os.path.isfile(path):
                        n=max(0,int(st.st_blocks)*512)
                        cur=db.execute('INSERT OR IGNORE INTO seen VALUES (?,?,?)',(int(st.st_dev),int(st.st_ino),n))
                        if cur.rowcount:
                            alloc+=n; files+=1
                            c=category(str(path)); cats[c]=cats.get(c,0)+n
                            if files % 10000 == 0:
                                done_bytes=db.execute('SELECT COALESCE(SUM(allocated),0) FROM parts').fetchone()[0]
                                atomic({'state':'running','updated_unix':time.time(),'root':str(root),'active_partition':key,'active_files':files,'allocated_bytes_unique':done_bytes+alloc,'completed_partitions':db.execute('SELECT COUNT(*) FROM parts').fetchone()[0],'roots':list(map(str,ROOTS)),'notes':'Long partitions publish periodic progress; no symlinks, hardlinks deduplicated globally.'})
                    else:
                        try:
                            with os.scandir(path) as it:
                                for child in it: stack.append(Path(child.path))
                        except OSError as e: errs+=1; errors.append({'path':str(path),'error':repr(e)})
                except OSError as e: errs+=1; errors.append({'path':str(path),'error':repr(e)})
            db.execute('INSERT INTO parts VALUES (?,?,?,?,?)',(key,alloc,files,errs,json.dumps(cats)))
            db.commit()
            rows=db.execute('SELECT COUNT(*),COALESCE(SUM(allocated),0),COALESCE(SUM(files),0),COALESCE(SUM(errors),0) FROM parts').fetchone()
            atomic({'state':'running','updated_unix':time.time(),'root':str(root),'last_partition':key,'last_partition_seconds':round(time.time()-start,2),'completed_partitions':rows[0],'allocated_bytes_unique':rows[1],'files_unique':rows[2],'stat_errors':rows[3],'roots':list(map(str,ROOTS)),'notes':'No symlink traversal; hardlinks deduplicated globally by (device,inode). Errors leave audit incomplete.'})
    rows=db.execute('SELECT COUNT(*),COALESCE(SUM(allocated),0),COALESCE(SUM(files),0),COALESCE(SUM(errors),0) FROM parts').fetchone()
    expected_paths=set()
    for root in ROOTS:
        try:
            for ent in os.scandir(root):
                try:
                    if ent.is_dir(follow_symlinks=False):
                        with os.scandir(ent.path) as it: children=[x.path for x in it]
                        if children: expected_paths.update(children)
                        else: expected_paths.add(ent.path)
                    else: expected_paths.add(ent.path)
                except OSError: expected_paths.add(ent.path)
        except OSError: pass
    indexed={r[0] for r in db.execute('SELECT path FROM parts')}
    missing=sorted(expected_paths-indexed)
    complete=(not missing and rows[3]==0 and not errors)
    cats={}
    for raw, in db.execute('SELECT categories FROM parts'):
        for k,v in json.loads(raw).items(): cats[k]=cats.get(k,0)+v
    atomic({'state':'complete' if complete else 'incomplete','updated_unix':time.time(),'completed_partitions':rows[0],'currently_expected_partitions':len(expected_paths),'currently_unaccounted_partitions':missing[:100],'allocated_bytes_unique':rows[1],'files_unique':rows[2],'stat_errors':rows[3],'category_allocated_bytes':cats,'errors_sample':errors[:100],'roots':list(map(str,ROOTS)),'notes':'Allocated st_blocks*512, hardlinks deduplicated globally by (device,inode), symlinks not followed. Unknown categories counted conservatively as potential dataset bytes. Re-run resumes completed top-level partitions; newly appearing entries are picked up. Removed entries remain conservatively counted.'})
    db.close()
if __name__=='__main__':
 try: main()
 except BaseException:
  atomic({'state':'failed','traceback':traceback.format_exc(),'updated_unix':time.time()}); raise
