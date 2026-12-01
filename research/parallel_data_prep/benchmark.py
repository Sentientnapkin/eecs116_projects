#!/usr/bin/env python3
"""Bounded, read-only replay of complete flights. Temporary metadata is removed."""
import concurrent.futures, hashlib, importlib.util, io, json, os, sys, tempfile, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
FULL=ROOT/'research/stage2_translation_full'
spec=importlib.util.spec_from_file_location('pipeline',FULL/'data_pipeline.py'); p=importlib.util.module_from_spec(spec); sys.modules[spec.name]=p; spec.loader.exec_module(p)

_FS = None
_BUILDER = None

def work(row):
    global _FS, _BUILDER
    timings={}; start=time.monotonic(); remote=[0]; retries=[]
    if _BUILDER is None: _BUILDER=p.load_builder()
    builder=_BUILDER
    with tempfile.TemporaryDirectory(prefix='translation_bench_') as tmp:
        p.METADATA_CACHE=Path(tmp)
        t=time.monotonic(); ep, src, _FS=p._source_episode(builder,dict(row),'train',_FS,remote,retries.append); timings['source']=time.monotonic()-t
        t=time.monotonic(); payload,dropped=builder.build_flight(ep,row,'train'); timings['build']=time.monotonic()-t
        t=time.monotonic()
        with np.load(row['cache_path'],allow_pickle=False) as c: rotations=np.asarray(c['Rcum0'],dtype=np.float32).reshape(-1,3,3)
        if len(rotations)!=len(payload['images0']) or not np.isfinite(rotations).all(): raise ValueError('invalid rotations')
        intr=np.asarray(payload['calibration_K_128'],dtype=np.float64)
        if intr.shape==(4,):
            fx,fy,cx,cy=intr; intr=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],dtype=np.float64)
        if intr.shape!=(3,3): raise ValueError('invalid intrinsics')
        payload['calibration_K_128']=intr; payload['input_gyro_prefix_rotation_body']=rotations
        payload['input_gyro_prefix_provenance']=np.array('measured gyro only; learned_c/prep2.py Rc[idx_end]; raw-frame phase0')
        timings['gyro']=time.monotonic()-t
        t=time.monotonic(); buf=io.BytesIO(); np.savez_compressed(buf,**payload); data=buf.getvalue(); timings['compress']=time.monotonic()-t
        original=FULL/'data/train'/f"{row['id']}.npz"; exact=hashlib.sha256(data).hexdigest()==p.sha(original)
        if not exact:
            with np.load(io.BytesIO(data),allow_pickle=False) as a, np.load(original,allow_pickle=False) as b:
                parity=set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k],equal_nan=True) if a[k].dtype.kind in 'fc' else np.array_equal(a[k],b[k]) for k in a.files)
        else: parity=True
        return {'id':row['id'],'remote_bytes':remote[0], 'retries':retries, 'exact_bytes':exact,'semantic_parity':parity,'timings':timings,'elapsed':time.monotonic()-start}

def main():
    rows,_,_=p.freeze_membership(); receipt=json.loads((FULL/'metadata_join_receipt.json').read_text())
    selected=[r for r in rows['train'] if r['id'] in receipt['records'] and (FULL/'data/train'/f"{r['id']}.npz").is_file()][:20]
    if len(selected)!=20: raise RuntimeError('need 20 complete flights')
    print(json.dumps({'event':'selected','ids':[r['id'] for r in selected]}),flush=True)
    for n in (1,2,4):
        t=time.monotonic()
        with concurrent.futures.ProcessPoolExecutor(max_workers=n) as pool: results=list(pool.map(work,selected))
        elapsed=time.monotonic()-t
        result={'workers':n,'elapsed_s':elapsed,'flights':len(results),'flights_per_s':len(results)/elapsed,'remote_bytes':sum(r['remote_bytes'] for r in results),'retries':sum(len(r['retries']) for r in results),'exact_bytes':sum(r['exact_bytes'] for r in results),'semantic_parity':sum(r['semantic_parity'] for r in results),'stage_sum_s':{k:sum(r['timings'][k] for r in results) for k in ('source','build','gyro','compress')},'results':results}
        print(json.dumps(result),flush=True)
if __name__=='__main__': main()
