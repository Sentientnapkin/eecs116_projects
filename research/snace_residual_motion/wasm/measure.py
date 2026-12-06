#!/usr/bin/env python3
"""Build actual Wasmtime fuel probes; deterministic weights, worst-case valid tracks."""
import argparse, hashlib, json, subprocess
from pathlib import Path
import numpy as np, wasmtime
P=Path(__file__).resolve().parent
clang=P.parents[3]/'tmp/viobench-toolchain/wasi-sdk/bin/clang'
wasm=P/'probe.wasm'
parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,help='optional global MLP trainer checkpoint (width=64)');args=parser.parse_args()
exports=['prep_output','weights','input','tracks','masks','hidden','output','image','prep','dense','set','gru','image_model','mixture','adaptation','temporal_conv']
f_dim=40
ck=None
if args.checkpoint:
 import torch
 ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
 if ck['kind'] != 'mlp': raise ValueError('checkpoint must be a global MLP')
 sd=ck['model']; keys=['net.0.weight','net.0.bias','net.2.weight','net.2.bias','net.4.weight','net.4.bias']
 if sd[keys[0]].shape[0]!=64: raise ValueError('probe requires width=64')
 f_dim=int(sd[keys[0]].shape[1])-16
subprocess.run([str(clang),'-O3','-ffp-contract=off','-msimd128',f'-DF={f_dim}',str(P/'probe.c'),'-Wl,--no-entry','-Wl,--export-memory',*[f'-Wl,--export={e}' for e in exports],'-lm','-o',str(wasm)],check=True)
cfg=wasmtime.Config();cfg.consume_fuel=True
engine=wasmtime.Engine(cfg);store=wasmtime.Store(engine);store.set_fuel(10**10)
linker=wasmtime.Linker(engine);linker.define_wasi();store.set_wasi(wasmtime.WasiConfig())
e=linker.instantiate(store,wasmtime.Module.from_file(engine,str(wasm))).exports(store);mem=e['memory'];rng=np.random.default_rng(116)
def put(name, values):mem.write(store,np.asarray(values,dtype='<f4').tobytes(),e[name](store))
weights=rng.normal(0,.05,30000).astype('<f4'); inputs=rng.normal(0,.5,256).astype('<f4'); inputs[f_dim+12:f_dim+16]=1; put('weights',weights);put('input',inputs);put('tracks',rng.normal(0,.5,720));put('masks',np.ones(60));put('hidden',rng.normal(0,.5,64));put('image',rng.random(2048))
rows={}
for name,arg in [('prep',None),('dense',None),('mixture',0),('mixture',1),('adaptation',None),('set',8),('set',16),('set',32),('set',60),('gru',None),('temporal_conv',None),('image_model',None)]:
 fuels=[]
 for i in range(5):
  before=store.get_fuel();e[name](store,*(() if arg is None else (arg,)));fuels.append(before-store.get_fuel())
 rows[name+(str(arg) if arg is not None else '')]={'max_fuel':max(fuels),'samples':fuels}
# Independent NumPy dense reference, matching exported C row-major weights.
def layer(z, pos, ni, no, relu=False):
 mat=weights[pos:pos+ni*no].reshape(no,ni); bias=weights[pos+ni*no:pos+ni*no+no]
 v=mat@z+bias
 return (np.maximum(v,0) if relu else v),pos+ni*no+no
put('input',inputs); e['dense'](store); ptr=e['output'](store)
actual=np.frombuffer(mem.read(store,ptr,ptr+12),dtype='<f4').copy()
v,p=layer(inputs[:f_dim+16],0,f_dim+16,64,True);v,p=layer(v,p,64,64,True);v,p=layer(v,p,64,3);expected=.25*np.tanh(v)
np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-6)
checkpoint_parity=None
if ck is not None:
 packed=np.concatenate([sd[k].detach().cpu().numpy().reshape(-1) for k in keys]).astype('<f4')
 put('weights',packed);put('input',inputs);e['dense'](store);actual=np.frombuffer(mem.read(store,ptr,ptr+12),dtype='<f4').copy()
 with torch.no_grad():
  v=torch.from_numpy(inputs[:f_dim+16].copy())
  for i in (0,2,4):
   v=torch.nn.functional.linear(v,sd[f'net.{i}.weight'],sd[f'net.{i}.bias'])
   if i!=4:v=torch.relu(v)
  expected=(.25*torch.tanh(v)).numpy()
 np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-6)
 checkpoint_parity={'path':str(args.checkpoint),'global_features':f_dim,'sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),'max_abs_error':float(np.max(np.abs(actual-expected)))}
result={'dense_seeded_numpy_max_abs_error':float(np.max(np.abs(actual-expected))),'assumptions':{'global_features':f_dim,'track_features':12,'visual_global_input':2*f_dim+16,'image_size':'2x32x32','track_mask':'all valid','weights':'seeded Gaussian, untrained'},'measurements':rows,'integrated_peak_frame_fuel':None,'checkpoint_parity':checkpoint_parity,'wasm_sha256':hashlib.sha256(wasm.read_bytes()).hexdigest()}
(P/'fuel.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
