"""bld.py NAME REP 'EXTRA DEFS' [SRC]"""
import sys,subprocess,os
R='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
name,rep,extra=sys.argv[1],int(sys.argv[2]),sys.argv[3]; src=sys.argv[4] if len(sys.argv)>4 else R+'po_msckf/tav_td.c'
px=['0.6','0.606','0.594'][rep]
top=''; ks=[]
for tok in extra.split():
    if '"' in tok: k,v=tok.split('=',1); top+=f'#define {k} {v}\n'
    else: ks.append(tok)
extra=' '.join(ks)
t=R+f'po_msckf/builds/{name}_src_r{rep}.c'; open(t,'w').write(top+open(src).read().replace('#define PIXEL_STD 0.6\n',f'#define PIXEL_STD {px}\n',1))
base='-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0 GOV_B=3.8e6 DETECT_MIN_SCORE=100'
print(subprocess.run(['python3',R+'server_twin/mk.py',f'po_{name}_r{rep}',base+' '+extra,t],capture_output=True,text=True,cwd=R+'server_twin'))
