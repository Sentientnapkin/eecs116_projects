import subprocess,sys,json,numpy as np,wasmtime
clang='/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/bin/clang'; res={}
for name,din,wid in (('W100',606,384),('W200',1206,384),('W200_w64',1206,64)):
    subprocess.run([clang,'-O3','-ffp-contract=off','-msimd128',f'-DDIN={din}',f'-DWID={wid}','fuel/resmlp.c','-Wl,--no-entry','-Wl,--export-memory','-Wl,--export=wp','-Wl,--export=xp','-Wl,--export=op','-Wl,--export=run','-lm','-o',f'fuel/{name}.wasm'],check=True)
    cfg=wasmtime.Config(); cfg.consume_fuel=True; eng=wasmtime.Engine(cfg); st=wasmtime.Store(eng); st.set_fuel(10**11)
    lk=wasmtime.Linker(eng); lk.define_wasi(); st.set_wasi(wasmtime.WasiConfig()); e=lk.instantiate(st,wasmtime.Module.from_file(eng,f'fuel/{name}.wasm')).exports(st)
    rng=np.random.default_rng(0); nw=din*wid+wid+4*2*(wid*wid+wid)+wid*12+12
    e['memory'].write(st,rng.normal(0,.05,nw).astype('<f4').tobytes(),e['wp'](st)); e['memory'].write(st,rng.normal(0,.5,din).astype('<f4').tobytes(),e['xp'](st))
    f=[]
    for _ in range(5): b=st.get_fuel(); e['run'](st); f.append(b-st.get_fuel())
    res[name]=dict(din=din,width=wid,fuel_per_inference=max(f),samples=f)
print(json.dumps(res,indent=1)); json.dump(res,open('res/fuel.json','w'),indent=1)
