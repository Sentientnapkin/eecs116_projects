#!/usr/bin/env python3
"""Compare seeded inputs against PyTorch and report Wasmtime guest fuel."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch, wasmtime
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'stage2_depth_full'))
from model import build_model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, default=HERE.parent/'stage2_depth_full/depth_cnn_epoch95.pt')
parser.add_argument('--wasm', type=Path, default=HERE/'inference.wasm')
parser.add_argument('--output', type=Path)
args = parser.parse_args()

torch.set_num_threads(1)
m=build_model(torch).eval(); m.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True)['model'],strict=True)
cfg=wasmtime.Config(); cfg.consume_fuel=True
engine=wasmtime.Engine(cfg); module=wasmtime.Module.from_file(engine,str(args.wasm)); store=wasmtime.Store(engine); store.set_fuel(100_000_000_000)
linker=wasmtime.Linker(engine); linker.define_wasi(); store.set_wasi(wasmtime.WasiConfig()); inst=linker.instantiate(store,module); ex=inst.exports(store); mem=ex['memory']; inp=ex['depth_input'](store); out=ex['depth_output'](store)
rng=np.random.default_rng(116); rows=[]
for i in range(2):
 x=rng.normal(0,0.5,(1,3,96,128)).astype(np.float32)
 with torch.no_grad(): expected=m(torch.from_numpy(x)).numpy().reshape(-1)
 mem.write(store,x.tobytes(),inp); before=store.get_fuel(); t=time.monotonic(); ex['depth_infer'](store); elapsed=time.monotonic()-t; fuel=before-store.get_fuel()
 actual=np.frombuffer(mem.read(store,out,out+48*64*4),dtype='<f4'); err=np.abs(actual-expected)
 rows.append({'frame':i,'fuel':fuel,'seconds':round(elapsed,3),'max_abs_log_depth_error':float(err.max()),'mean_abs_log_depth_error':float(err.mean())})
 print(json.dumps(rows[-1]),flush=True)
 if not np.allclose(actual,expected,atol=3e-4,rtol=3e-4): raise SystemExit('parity failed')
if args.output:
 args.output.write_text(json.dumps({'frames':rows,'peak_fuel':max(x['fuel'] for x in rows)},indent=2)+'\n')
