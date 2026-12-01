#!/usr/bin/env python3
"""Wait for matching track companions and launch the first real-data set pilot."""
import json
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

from launch_when_ready import DATA, OUT, ROSTER, SHARDS, atomic, run_model


def main():
    roster=json.loads(ROSTER.read_text())
    if {r['asset'] for r in roster['train']} & {r['asset'] for r in roster['val']}:
        raise ValueError('training and validation assets overlap')
    cohort={'train':roster['train'][:16], 'val':roster['val']}
    work=OUT/'set_smoke16'
    work.mkdir(parents=True,exist_ok=True)
    manifest=work/'manifest.json'
    while not manifest.exists():
        ready={}
        for split,rows in cohort.items():
            ready[split]=[]
            for row in rows:
                name=row['id']+'.npz'
                base=SHARDS/split/name
                track=DATA/'track_shards_v2'/split/name
                if base.is_file() and track.is_file():
                    ready[split].append((base,track))
        atomic(work/'status.json',{'phase':'waiting','paired_train_ready':len(ready['train']),
                                   'paired_val_ready':len(ready['val'])})
        if all(len(ready[k])==len(cohort[k]) for k in cohort):
            files={}
            for split,rows in ready.items():
                folder=work/split
                folder.mkdir(exist_ok=True)
                files[split]=[]
                for base,track in rows:
                    with np.load(base,allow_pickle=False) as x, np.load(track,allow_pickle=False) as t:
                        np.testing.assert_array_equal(x['endpoint_ns'],t['endpoint_ns'])
                        path=folder/base.name
                        np.savez_compressed(path,**{k:x[k] for k in x.files if k!='images'},
                                            tracks=t['tracks'],track_mask=t['track_mask'])
                        files[split].append(str(path))
            atomic(manifest,{**files,'membership':cohort})
        else:
            time.sleep(15)
    atomic(work/'status.json',{'phase':'training','train_flights':16})
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={n:pool.submit(run_model,manifest,'set',(gpu,0,'visual_temporal'),2,
                            track_budget=n,run_name=f'set_{n}') for n,gpu in [(16,2),(32,6)]}
        codes={n:job.result() for n,job in jobs.items()}
    atomic(work/'status.json',{'phase':'complete' if all(c==0 for c in codes.values()) else 'failed',
                               'returncodes':codes})
    raise SystemExit(int(any(codes.values())))


if __name__=='__main__':
    main()
