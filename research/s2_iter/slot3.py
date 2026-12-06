import sys,json,shutil
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/s2_iter')
from s2lib import *
from concurrent.futures import ThreadPoolExecutor
SRC=S2/'tav_s2.c'
def cfg(name,p,extra):
    return name,p,extra
def run(name,p,extra,reps=(0,1,2),twin=True,pool='val749'):
    names=[]
    for k in reps:
        q=dict(p);q['PIXEL_STD']=p['PIXEL_STD']*[1,1.01,0.99][k]
        tag=f's2_{name}_r{k}';w=lib.build(tag,SRC,lib.BASE2+' '+defs(q)+' '+extra)
        d=S2/'builds'/tag;d.mkdir(parents=True,exist_ok=True)
        shutil.copy(w,d/'solution.wasm');(d/'flags.txt').write_text(lib.BASE2+' '+defs(q)+' '+extra+'\n')
        n=f'st_{tag}'
        if twin: lib.evalpool(n,w,lib.ST/'pools/v2_72',cleanup=False)
        lib.evalpool(n,w,G/'pools'/pool,cleanup=True)
        names.append(n)
    r=summarize(names);r['twin']=lib.score('s2_'+name);r['extra']=extra
    json.dump(r,open(S2/'res'/(name+'.json'),'w'),default=str);return r
CF=[('sf80',B149,'F1_CTL=1 F1_SF=1 F1_S=0.80'),('sf75',B149,'F1_CTL=1 F1_SF=1 F1_S=0.75'),('sf85',B149,'F1_CTL=1 F1_SF=1 F1_S=0.85'),
    ('b149d100',revert(B149,'a'),'')]
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex: list(ex.map(lambda c:run(*c),CF))
    open(S2/'slot3.done','w').write('x')
