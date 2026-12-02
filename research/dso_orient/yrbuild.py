"""yrbuild.py NAME "DEFS" (builds 3 reps of sf80+YR harness, evals on pool61 at 8 workers each). DEFS e.g. 'YR=1 YR_MODE=3 YR_S=0.01 YR_TAB="/path"' (TAB path given as YR_TAB=/path). usage: yrbuild.py NAME DEFS [pool]"""
import sys,shutil,subprocess,os,threading
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/s1_sweeps')
import lib
D='/data/backups/rganapa/Sebastian/eecs116_projects/research/dso_orient/'
name,extra=sys.argv[1],sys.argv[2]; pool=sys.argv[3] if len(sys.argv)>3 else lib.R/'m1_dpvo_micro/pool61'
base=open(lib.R/'s2_iter/builds/s2_sf80_r0/flags.txt').read().strip()
out=[]
KEEP=(os.environ.get("KEEP")!="1") if False else (os.environ.get("KEEP","0")!="1")
def go(k):
    f=[1,1.01,0.99][k]; d=base.replace('S1_PIXEL_STD=0.61692292','S1_PIXEL_STD=%.8f'%(0.61692292*f))
    top=''
    kv=dict(x.split('=',1) for x in extra.split() if '=' in x)
    tab=kv.pop('YR_TAB',None)
    if kv.get('YR')=='1' or 'YR' in kv: pass
    src=D+f'builds/{name}_r{k}.c'
    s=open(D+'tav_s2y.c').read()
    hdr=''.join(f'#define {a} {b}\n' for a,b in kv.items())
    if tab: hdr+=f'#define YR_TAB "{tab}"\n'
    open(src,'w').write(hdr+s)
    w=lib.build(f'dso_{name}_r{k}',src,d)
    o=lib.evalpool(f'do_{name}_r{k}',w,pool,workers=8,cleanup=KEEP)
    out.append((k,o))
ts=[threading.Thread(target=go,args=(k,)) for k in range(3)]
[t.start() for t in ts]; [t.join() for t in ts]
for k,o in sorted(out): print(k,o)
open(D+f'done/yr_{name}','w').write('ok')
