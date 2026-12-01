#!/usr/bin/env python3
"""Export an MLP/GRU checkpoint and test sequential PyTorch/Wasmtime parity.

Development prerequisite only: this does not qualify or embed a model. The
feature schema must be the exact training schema. The generated header contains
weights and training-only normalization, never an implicit feature ordering.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
import wasmtime

HERE = Path(__file__).resolve().parent
CLANG = Path('/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/bin/clang')


def array(name, value):
    data = np.asarray(value, dtype=np.float32).reshape(-1)
    if not np.isfinite(data).all():
        raise ValueError(f'nonfinite {name}')
    # Exact float32 values; hexadecimal literals avoid decimal conversion loss.
    return f'static const float {name}[{len(data)}]={{' + ','.join(float(x).hex()+'f' for x in data) + '};\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--schema', type=Path, required=True, help='JSON array of feature names in checkpoint order')
    p.add_argument('--out', type=Path, required=True, help='new output directory for header, wasm and report')
    p.add_argument('--cap', type=float, required=True, help='actual model radial output cap in meters; 0 means uncapped')
    p.add_argument('--lineage', required=True, help='explicit base solution lineage')
    args = p.parse_args()
    os.environ.update(TMPDIR='/tmp', HF_HOME='/data/backups/rganapa/Sebastian/tmp/hf', HF_DATASETS_CACHE='/data/backups/rganapa/Sebastian/tmp/hf')
    if not np.isfinite(args.cap) or args.cap < 0: raise ValueError('invalid cap')
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    kind, sd = ck['kind'], ck['model']
    checkpoint_cap = ck.get('args', {}).get('max_residual_m')
    if checkpoint_cap is not None and not np.isclose(float(checkpoint_cap), args.cap, rtol=0, atol=1e-9):
        raise ValueError('cap does not match checkpoint configuration')
    if kind not in ('mlp', 'gru', 'tcn', 'set'): raise ValueError('only mlp, gru, tcn and set are supported')
    schema = json.loads(args.schema.read_text())
    track_schema = schema.get('track_features') if isinstance(schema, dict) else None
    if isinstance(schema, dict):
        entries = schema['global_features']
        if schema.get('F') != len(entries) or [x['index'] for x in entries] != list(range(len(entries))): raise ValueError('invalid schema indices or F')
        schema = [x['name'] for x in entries]
    if not isinstance(schema, list) or not all(isinstance(s,str) and s for s in schema) or len(set(schema)) != len(schema):
        raise ValueError('schema must be an array of unique feature names')
    stored_schema = ck.get('feature_names')
    if stored_schema is not None and stored_schema != schema: raise ValueError('schema does not match checkpoint')
    mean = np.asarray(ck['stats']['mean'], np.float32); std = np.asarray(ck['stats']['std'], np.float32)
    f = len(schema)
    if mean.shape != (f,) or std.shape != (f,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std < 1e-6):
        raise ValueError('invalid checkpoint normalization or schema dimension')
    if kind == 'mlp':
        h = sd['net.0.weight'].shape[0]
        specs = [('w_0','net.0.weight',(h,f+16)),('b_0','net.0.bias',(h,)),('w_2','net.2.weight',(h,h)),('b_2','net.2.bias',(h,)),('w_4','net.4.weight',(3,h)),('b_4','net.4.bias',(3,))]
    elif kind == 'gru':
        h = sd['input_net.0.weight'].shape[0]
        specs = [('w_input','input_net.0.weight',(h,2*f+16)),('b_input','input_net.0.bias',(h,)),('w_ih','gru.weight_ih',(3*h,h)),('b_ih','gru.bias_ih',(3*h,)),('w_hh','gru.weight_hh',(3*h,h)),('b_hh','gru.bias_hh',(3*h,)),('w_head','head.weight',(3,h)),('b_head','head.bias',(3,))]
    elif kind == 'tcn':
        h = sd['input_net.0.weight'].shape[0]
        specs = [('w_input','input_net.0.weight',(h,2*f+16)),('b_input','input_net.0.bias',(h,)),('w_conv1','conv1.weight',(h,3*h)),('b_conv1','conv1.bias',(h,)),('w_conv2','conv2.weight',(h,3*h)),('b_conv2','conv2.bias',(h,)),('w_head','head.weight',(3,h)),('b_head','head.bias',(3,))]
    else:
        h=sd['head.0.weight'].shape[0]; d=sd['track_net.0.weight'].shape[1]
        if track_schema is not None and (len(track_schema) != d or [x['index'] for x in track_schema] != list(range(d))): raise ValueError('track schema mismatch')
        if ck.get('args', {}).get('track_budget',16) != 16: raise ValueError('set probe requires track budget 16')
        specs=[('w_track0','track_net.0.weight',(16,d)),('b_track0','track_net.0.bias',(16,)),('w_track2','track_net.2.weight',(16,16)),('b_track2','track_net.2.bias',(16,)),('w_head0','head.0.weight',(h,2*f+48)),('b_head0','head.0.bias',(h,)),('w_head2','head.2.weight',(h,h)),('b_head2','head.2.bias',(h,)),('w_head4','head.4.weight',(3,h)),('b_head4','head.4.bias',(3,))]
    if set(sd) != {key for _,key,_ in specs}: raise ValueError('unsupported model parameters, including uncertainty heads')
    for _,key,shape in specs:
        if tuple(sd[key].shape) != shape: raise ValueError(f'{key}: expected {shape}')
    args.out.mkdir(parents=True, exist_ok=False)
    header = f'#pragma once\n#define F {f}\n#define H {h}\n#define KIND_GRU {int(kind == "gru")}\n#define KIND_TCN {int(kind == "tcn")}\n#define KIND_SET {int(kind == "set")}\n#define D {d if kind == "set" else 1}\n#define HAS_CAP {int(args.cap > 0)}\n#define CAP {float(np.float32(args.cap)).hex()}f\n'
    header += array('mean',mean) + array('inv_std',1/std)
    for name,key,_ in specs: header += array(name,sd[key].detach().numpy())
    (args.out/'residual_weights.h').write_text(header)
    wasm = args.out/'probe.wasm'
    exports = ['features','feature_mask','prior_values','prior_mask','output','hidden','reset','infer']
    if kind == 'set': exports += ['tracks','track_mask']
    env = os.environ.copy()
    subprocess.run([str(CLANG),'-O3','-nostartfiles','-ffp-contract=off','-msimd128','-I',str(args.out.resolve()),str(HERE/'runtime.c'),'-Wl,--no-entry','-Wl,--export-memory',*[f'-Wl,--export={x}' for x in exports],'-lm','-o',str(wasm)],check=True,env=env)
    config=wasmtime.Config(); config.consume_fuel=True
    store=wasmtime.Store(wasmtime.Engine(config)); store.set_fuel(10**9)
    module=wasmtime.Module.from_file(store.engine,str(wasm))
    if list(module.imports): raise ValueError('probe has external imports')
    e=wasmtime.Instance(store,module,[]).exports(store); mem=e['memory']
    rng=np.random.default_rng(116); max_err=0.; fuels=[]; state=torch.zeros(h)
    tcn_history=[]
    with torch.no_grad():
        for step in range(96):
            reset=step in (0,17,51)
            if reset: e['reset'](store); state.zero_(); tcn_history=[]
            raw=rng.normal(size=f).astype(np.float32); mask=(rng.random(f)>.15).astype(np.float32)
            priors=rng.normal(scale=.1,size=12).astype(np.float32); pm=(rng.random(4)>.25).astype(np.float32)
            for name,v in [('features',raw),('feature_mask',mask),('prior_values',priors),('prior_mask',pm)]:
                mem.write(store,v.astype('<f4').tobytes(),e[name](store))
            if kind == 'set':
                tr=rng.normal(size=(60,d)).astype(np.float32); tm=(rng.random(60)>.5).astype(np.float32)
                if step % 10 == 0: tm[:]=0
                for name,v in [('tracks',tr),('track_mask',tm)]: mem.write(store,v.astype('<f4').tobytes(),e[name](store))
            before=store.get_fuel(); e['infer'](store); fuels.append(before-store.get_fuel())
            ptr=e['output'](store); actual=np.frombuffer(mem.read(store,ptr,ptr+12),dtype='<f4').copy()
            x=torch.from_numpy(np.where(mask>0,(raw-mean)*(1/std),0).astype(np.float32))
            pvals=torch.from_numpy(priors.reshape(4,3)*pm[:,None]).flatten(); p_mask=torch.from_numpy(pm)
            if kind == 'mlp':
                x=torch.cat((x,pvals,p_mask))
                for i in (0,2,4):
                    x=torch.nn.functional.linear(x,sd[f'net.{i}.weight'],sd[f'net.{i}.bias'])
                    if i != 4: x=torch.relu(x)
            elif kind == 'set':
                x=torch.cat((x,torch.from_numpy(mask),pvals,p_mask))
                selected=torch.from_numpy(tr[tm>0][:16])
                if len(selected):
                    enc=torch.relu(torch.nn.functional.linear(selected,sd['track_net.0.weight'],sd['track_net.0.bias']))
                    enc=torch.relu(torch.nn.functional.linear(enc,sd['track_net.2.weight'],sd['track_net.2.bias']))
                    pooled=torch.cat((enc.mean(0),enc.max(0).values))
                else: pooled=torch.zeros(32)
                x=torch.cat((x,pooled))
                for i in (0,2,4):
                    x=torch.nn.functional.linear(x,sd[f'head.{i}.weight'],sd[f'head.{i}.bias'])
                    if i != 4: x=torch.relu(x)
            else:
                x=torch.cat((x,torch.from_numpy(mask),pvals,p_mask))
                x=torch.relu(torch.nn.functional.linear(x,sd['input_net.0.weight'],sd['input_net.0.bias']))
                if kind == 'gru':
                    state=torch._VF.gru_cell(x[None], state[None], sd['gru.weight_ih'], sd['gru.weight_hh'], sd['gru.bias_ih'], sd['gru.bias_hh'])[0]
                    x=torch.nn.functional.linear(state,sd['head.weight'],sd['head.bias'])
                else:
                    tcn_history.append(x)
                    xs=torch.stack(tcn_history)
                    def shift(v,n): return torch.cat((torch.zeros_like(v[:min(n,len(v))]),v[:-n] if len(v)>n else v[:0]))
                    first=torch.cat((xs,shift(xs,1),shift(xs,2)),dim=-1)
                    hs=xs+torch.relu(torch.nn.functional.linear(first,sd['conv1.weight'],sd['conv1.bias']))
                    second=torch.cat((hs,shift(hs,2),shift(hs,4)),dim=-1)
                    hs=hs+torch.relu(torch.nn.functional.linear(second,sd['conv2.weight'],sd['conv2.bias']))
                    x=torch.nn.functional.linear(hs[-1],sd['head.weight'],sd['head.bias'])
            if args.cap:
                x=args.cap*torch.tanh(x)
                x=x*torch.clamp(args.cap/torch.linalg.vector_norm(x).clamp_min(1e-12),max=1.0)
            max_err=max(max_err,float(np.max(np.abs(actual-x.numpy()))))
    report={'kind':kind,'lineage':args.lineage,'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),'schema_sha256':hashlib.sha256(args.schema.read_bytes()).hexdigest(),'features':schema,'feature_count':f,'hidden':h,'cap_m':args.cap,'samples':len(fuels),'reset_steps':[0,17,51],'max_abs_error':max_err,'max_fuel':max(fuels),'mean_fuel':float(np.mean(fuels)),'parity_pass':max_err<1e-6,'fuel_pass':max(fuels)<250000,'wasm_imports':0,'wasm_sha256':hashlib.sha256(wasm.read_bytes()).hexdigest()}
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
    if not report['parity_pass'] or not report['fuel_pass']: raise SystemExit(1)

if __name__ == '__main__': main()
