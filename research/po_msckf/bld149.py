"""bld149.py NAME REP 'EXTRA DEFS' [SRC] -> builds/NAME_rREP (B149 flags of s1B149_r{REP} + extra; quoted-string defs go to file top)"""
import sys,subprocess,hashlib,os,shutil
R='/data/backups/rganapa/Sebastian/eecs116_projects/research/'; P=R+'po_msckf/'
name,rep,extra=sys.argv[1],int(sys.argv[2]),sys.argv[3]; src=sys.argv[4] if len(sys.argv)>4 else P+'b149/tav_b149po.c'
base=open(R+f's1_sweeps/final/s1B149_r{rep}/flags.txt').read().strip()
top='';ks=[]
for tok in extra.split():
    if '"' in tok: k,v=tok.split('=',1); top+=f'#define {k} {v}\n'
    else: ks.append(tok)
# overriding an S1_ flag: drop it from base
kd={t.split('=')[0] for t in ks}
base=' '.join(t for t in base.split() if t.split('=')[0] not in kd)
t=P+f'builds/{name}_src_r{rep}.c'; open(t,'w').write(top+open(src).read())
r=subprocess.run(['python3',R+'server_twin/mk.py',f'po_{name}_r{rep}',base+' '+' '.join(ks),t],capture_output=True,text=True,cwd=R+'server_twin')
if r.returncode: print(r.stdout[-800:],r.stderr[-800:]); sys.exit(1)
d=P+f'builds/{name}_r{rep}'; shutil.rmtree(d,ignore_errors=True); shutil.move(R+f'server_twin/builds/po_{name}_r{rep}',d)
print(name,rep,hashlib.sha256(open(d+'/solution.wasm','rb').read()).hexdigest()[:8])
