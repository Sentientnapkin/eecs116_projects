#!/usr/bin/env python3
"""Matched source and information ablations on the frozen activated flights."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
FOLLOW = WORK/'followup'
sys.path.insert(0, str(FOLLOW))
from run import evaluate, sha, summarize, TOOL, NATIVE, write_json

ARMS = {
    'off': ('row30', 'off'), 'cnn': ('row30', 'cnn'),
    'exact': ('row30', 'exact'), 'exact_iid': ('row30', 'iid'),
    'exact_scale': ('row30', 'scale'), 'cnn_descaled': ('row30', 'descaled'),
    'cnn_sigma60': ('row60', 'cnn'), 'cnn_16x12': ('row30', 'pool16'),
    'cnn_8x6': ('row30', 'pool8'), 'cnn_4x3': ('row30', 'pool4'),
    'cnn_global': ('row30', 'global'), 'cnn_fixed8m': ('row30', 'fixed8m'),
    'cnn_near_far': ('row30', 'quantiles'), 'cnn_shuffle': ('row30', 'shuffle'),
    'information_only': ('zero', 'cnn'),
}


def build(name, source, sigma):
    out = HERE/'build'/name
    out.mkdir(parents=True, exist_ok=True)
    path = out/'solution.c'
    if not path.exists() or path.read_text() != source:
        path.write_text(source)
    shutil.copyfile(FOLLOW/'build/row30/CMakeLists.txt', out/'CMakeLists.txt')
    flags=f'-DMETRIC_DEPTH_MODE=3 -DMETRIC_DEPTH_SIGMA={sigma}'
    commands=(
        ['cmake','-S',out,'-B',out/'out',f'-DCMAKE_TOOLCHAIN_FILE={TOOL}',
         f'-DVIOBENCH_NATIVE_DIR={NATIVE}',f'-DCMAKE_C_FLAGS={flags}'],
        ['cmake','--build',out/'out','-j1'],
    )
    for cmd in commands:
        subprocess.run(cmd,check=True)
    return out/'out/solution.wasm'


class Sources:
    def __init__(self, cache, seed):
        self.cache=cache
        self.first=int(cache.ts[9])
        self.end=int(cache.ts[0])+2_000_000_000
        self.seed=seed
        self.scale={}
        # Persistent episode scale, approximating the observed shared log errors.
        rng=np.random.default_rng(seed)
        self.shared_bias=float(rng.normal(0,.18))

    def get(self, timestamp, mode):
        if not self.first<=timestamp<self.end:
            return None
        if mode in ('cnn','exact'):
            return self.cache.get(timestamp,mode)
        if mode in ('iid','scale'):
            exact=self.cache.get(timestamp,'exact')
            if mode=='scale':
                return exact*np.float32(np.exp(self.shared_bias))
            # Fixed seed by exposure. Pixel-local synthetic noise is sampled through the same lookup as the CNN.
            rng=np.random.default_rng([self.seed,timestamp])
            return exact*np.exp(rng.normal(0,.25,exact.shape)).astype(np.float32)
        pred=self.cache.get(timestamp,'cnn')
        if mode=='descaled':
            exact=self.cache.get(timestamp,'exact')
            valid=(exact>.1)&(exact<100)&(pred>.1)&(pred<100)
            if valid.any():
                key=int(timestamp)
                if key not in self.scale:
                    self.scale[key]=float(np.median(np.log(pred[valid]/exact[valid])))
                return pred*np.float32(np.exp(-self.scale[key]))
            return pred
        if mode.startswith('pool'):
            width=int(mode[4:])
            height=width*3//4
            sy,sx=96//height,128//width
            return np.median(pred.reshape(height,sy,width,sx),axis=(1,3)).repeat(sy,axis=0).repeat(sx,axis=1)
        if mode=='global':
            return np.full_like(pred,np.median(pred))
        if mode=='fixed8m':
            return np.full_like(pred,8.)
        if mode=='quantiles':
            q=np.quantile(pred,[.25,.5,.75])
            return np.where(pred<q[1],q[0],q[2]).astype(np.float32)
        if mode=='shuffle':
            rng=np.random.default_rng([self.seed,timestamp,2])
            return rng.permutation(pred.ravel()).reshape(pred.shape)
        raise ValueError(mode)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=116)
    parser.add_argument('--noise-only',action='store_true')
    args=parser.parse_args()
    source=(FOLLOW/'build/row30/solution.c').read_text()
    zero='rr[row]=w*depth_residual;'
    assert source.count(zero)==1
    variants={'row30':FOLLOW/'build/row30/out/solution.wasm'}
    arms=ARMS
    if args.noise_only:
        arms={key:ARMS[key] for key in ('off','cnn','exact_iid','exact_scale')}
    else:
        variants.update(row60=build('row60',source,.60),
                        zero=build('zero',source.replace(zero,'rr[row]=0;'),.30))
    hashes={k:sha(v) for k,v in variants.items()}
    gate_file=WORK/'gates/confirmation_summary.json'
    gate=json.loads(gate_file.read_text())
    assert gate['completed']==32
    activated=[r for r in gate['flights'] if r['geometry']['enabled']]
    assert len(activated)==5
    dest=HERE/f'seed{args.seed}'
    dest.mkdir(exist_ok=True)
    write_json(dest/'manifest.json',{'gate_sha256':sha(gate_file),'module_sha256':hashes,
                                    'episodes':[r['episode'] for r in activated],'arms':arms})
    results=[]
    for r in activated:
        eid=r['episode']
        archive=Path(r['cohort']['path'])
        cache=WORK/'confirmation/cache'/(eid+'.npz')
        seed=int.from_bytes(hashlib.sha256(f'{args.seed}:{eid}'.encode()).digest()[:4],'little')
        rec=evaluate(archive,cache,variants,hashes,arms=arms,
                     cache_adapter=lambda c: Sources(c,seed),output_dir=dest/'runs')
        for new,old in [('off','off'),('cnn','geometry_gate')]:
            if abs(rec['scores'][new]['ate_m']-r['scores'][old]['ate_m'])>1e-8:
                raise RuntimeError(f'{eid}: {new} differs from frozen gate')
        results.append(rec)
        summarize(results,len(activated),arms=arms,output=dest/'summary.json')
        print(eid,{k:round(v['ate_m'],4) for k,v in rec['scores'].items()},flush=True)


if __name__=='__main__':
    main()
