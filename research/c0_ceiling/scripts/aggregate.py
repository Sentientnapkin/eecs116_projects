import json, os, numpy as np, sys
C='/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/'
G=json.load(open(C+'flights.json')); GR={'Room':G['room'],'w13':G['w13'],'rest26':G['rest26']}
ref={}
for r in range(3):
    for x in json.load(open(f'/data/backups/rganapa/Sebastian/gen3/evals/st_g38d100_r{r}__val749.json')):
        ref.setdefault(x['id'],[]).append(x['ate'])
ref={k:float(np.mean(v)) for k,v in ref.items()}
SYS={'orb_loop':'ORB3 VI loop ON','orb_noloop':'ORB3 VI loop OFF','orb_loophi':'ORB3 VI loop ON, 3000 feat/low FAST','dbaf':'DBA-Fusion VIO','dpvo_vo':'DPVO (visual)','dpvo_slam':'DPV-SLAM loop (visual)'}
FAIL=3.0
def stat(v):
    v=np.array(v,float); return (f"{v.mean():.3f}",f"{np.median(v):.3f}") if len(v) else ('-','-')
out=[]; res={}
for s in SYS:
    p=C+f'out/{s}/scores.json'
    if os.path.exists(p): res[s]=json.load(open(p))
def val(s,f,mode,key):
    r=res[s].get(f)
    if r is None: return None
    d=r.get(mode,{}); 
    return d.get(key) if d.get('first') is not None else None
def table(mode,key,title,fillfail=True):
    out.append(f"\n### {title}\n\n| system | scene | n | mean | median | fail(>{FAIL}m or no-init) | mean excl fail |\n|---|---|---|---|---|---|---|")
    for s in res:
        for sc,fl in GR.items():
            vals=[val(s,f,mode,key) for f in fl if f in res[s]]
            n=len(vals)
            if n==0: continue
            v=[x if x is not None else 10.0 for x in vals]   # no-init -> 10 m placeholder (identity-filled would be path-length scale)
            fail=sum(1 for x in v if x>FAIL); ok=[x for x in v if x<=FAIL]
            m,md=stat(v); out.append(f"| {SYS[s]} | {sc} | {n}/{len(fl)} | {m} | {md} | {fail} | {stat(ok)[0]} |")
    out.append(f"| g38d100 (wasm, 3-rep mean) | ref | | | | | |")
    for sc,fl in GR.items():
        v=[ref[f] for f in fl if f in ref]; m,md=stat(v); out.append(f"| g38d100 | {sc} | {len(v)} | {m} | {md} | {sum(x>FAIL for x in v)} | |")
table('causal','ate_post_B','HEADLINE ceiling: causal, from first valid frame onward, GT-anchored at first valid frame (frames lost before init excluded)')
table('final','ate_post_B','HEADLINE ceiling (offline): final trajectory, from first valid frame onward, GT-anchored')
table('causal','ate_valid_B','Causal, GT-anchored, RMSE over valid (tracked, initialised) frames only')
table('causal','ate_A','Causal online, VIOBench-style (first-estimate frame, identity before init, hold-last after loss), frames 0-1199, ATE m')
table('causal','ate90_A','Causal online, frames 90-1199')
table('final','ate_A','Final offline, frames 0-1199')
table('causal','ate_B','Causal, GT-anchored at first valid frame (pure tracking error, init alignment removed), frames 0-1199')
table('final','ate_B','Final offline, GT-anchored')
table('causal','sim3','Diagnostic: Sim3-aligned ATE, causal stream')
table('final','sim3','Diagnostic: Sim3-aligned ATE, final trajectory')
out.append("\n### Frames lost before init (median first valid frame)\n\n| system | mode | Room | w13 | rest26 |\n|---|---|---|---|---|")
for s in res:
    for mode in ('causal','final'):
        row=[]
        for sc,fl in GR.items():
            v=[res[s][f][mode].get('first') for f in fl if f in res[s]]; v=[1200 if x is None else x for x in v]
            row.append(f"{np.median(v):.0f}" if v else '-')
        out.append(f"| {SYS[s]} | {mode} | "+" | ".join(row)+" |")
out.append("\n### Causal penalty (final - causal, mean ATE_A over flights where both defined) and loop ON - OFF delta\n")
for s in res:
    for sc,fl in GR.items():
        d=[val(s,f,'causal','ate_A')-val(s,f,'final','ate_A') for f in fl if f in res[s] and val(s,f,'causal','ate_A') is not None and val(s,f,'final','ate_A') is not None]
        if d: out.append(f"- {SYS[s]} / {sc}: causal-minus-final = {np.mean(d):+.3f} m (n={len(d)})")
if 'orb_loop' in res and 'orb_noloop' in res:
    for mode in ('causal','final'):
        for sc,fl in GR.items():
            d=[val('orb_loop',f,mode,'ate_A')-val('orb_noloop',f,mode,'ate_A') for f in fl if f in res['orb_loop'] and f in res['orb_noloop'] and val('orb_loop',f,mode,'ate_A') is not None and val('orb_noloop',f,mode,'ate_A') is not None]
            if d: out.append(f"- ORB3 loop ON minus OFF, {mode}, {sc}: {np.mean(d):+.3f} m (n={len(d)}, wins ON {sum(x<0 for x in d)})")
open(C+'tables.md','w').write("\n".join(out)); print("\n".join(out))
