import json,glob,os
P='/data/backups/rganapa/Sebastian/eecs116_projects/research/h4_wasm_probe/'
shapes=['a_dpvo','b_jamma','c1_alltracker','c2_memfof','d_vits16']
rows=[];per={}
for s in shapes:
    J=json.load(open(P+f'hdr/{s}.json'))
    for p in ['f32','i8']:
        for rx in ['','rx']:
            d={}
            for st in (2,5,10):
                f=P+f'runs/m{rx}_{s}_{p}_s{st}.json'
                m=json.load(open(f))['steps']; d[st]=m
            F=sum(x[0] for x in d[10][:10])/1e9; Wl=sum(x[1] for x in d[10][:10])
            mb=os.path.getsize(P+f'builds/{s}_{p}_s10_sl'+('_rx' if rx else '')+'/solution.wasm')/2**20
            per[(s,p,rx)]=dict(F=F,wall=Wl,MB=mb,GMAC=J['GMAC'],params=J['params'],peak={st:max(x[0] for x in d[st])/1e9 for st in d},pwall={st:max(x[1] for x in d[st]) for st in d},
              meanwall={st:sum(x[1] for x in d[st])/len(d[st]) for st in d})
out=['| shape | prec | MiB | params M | GMAC/kf | fuel/kf G | fuel/MAC | wall/kf ms | 2Hz peak G (ms) | 5Hz | 10Hz | verdict |','|'+'---|'*12]
for (s,p,rx),v in per.items():
    lab={'f32':'FP32','i8':'INT8'}[p]+(' relaxed' if rx else '')
    def cell(st): return '%.1f (%d)'%(v['peak'][st],v['pwall'][st])
    ok=[st for st in (10,5,2) if v['peak'][st]<=10 and v['MB']<=128 and v['pwall'][st]<=1000/ (20/st) *1.0 ]
    out.append(f"| {s} | {lab} | {v['MB']:.0f} | {v['params']/1e6:.1f} | {v['GMAC']:.1f} | {v['F']:.1f} | {v['F']/v['GMAC']:.2f} | {v['wall']:.0f} | {cell(10)} | {cell(5)} | {cell(2)} | |")
print('\n'.join(out))
json.dump({'|'.join(k):v for k,v in per.items()},open(P+'runs/agg.json','w'),indent=1)
