import sys,json,os,re,statistics as st,threading
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/s1_sweeps/pylib')
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/s1_sweeps')
import lib
from sweepB import P,defs
S2=lib.R/'s2_iter';G=lib.G
# B149 params from flags
fl=open(lib.S/'final/s1B149_r0/flags.txt').read()
B149={}
for k,(kd,lo,hi,b) in P.items():
    if k=='RCM': continue
    m=re.search(r'S1_%s=(\S+)'%k,fl);v=float(m.group(1));B149[k]=int(v) if kd=='i' else v
B149['RCM']=518.373/450.0
BASE={k:b for k,(kd,lo,hi,b) in P.items()};BASE['PIXEL_STD']=B149['PIXEL_STD']
GROUPS={'a':['DETECT_MIN_SCORE'],'b':['KLT_MIN_EIG','KLT_MAX_ERR','KLT_ITERS'],'c':['GYRO_NOISE','ACCEL_NOISE','GYRO_BIAS_WALK','ACCEL_BIAS_WALK'],
 'd':['CHI2_Z','MAX_UPDATE_FEATURES','AN_DTH','AN_CEF','FC_RMAX','EDGE_PIX','EDGE_RMAX'],'e':['LV_PSCALE','LV_PERIOD','VVP_SIG'],'f':['GOV_B','RCM']}
def revert(p,gs):
    q=dict(p)
    for g in gs:
        for k in GROUPS[g]: q[k]=BASE[k]
    return q
W={'room':(12/24,1/12),'warehouse':(6/24,4/6),'forest':(6/24,1/6)}
def swm(rows):
    tot=0
    for c,(wc,hv) in W.items():
        h=[r['ate'] for r in rows if r['setting_class']==c and r['start']=='hover'];m=[r['ate'] for r in rows if r['setting_class']==c and r['start']!='hover']
        tot+=wc*(hv*st.mean(h)+(1-hv)*st.mean(m))
    return tot
def summarize(names,pool='val749',ids=None):
    """names: eval names (reps). returns dict R,W,F,wt (mean over reps),peak,plain"""
    out=dict(R=[],W=[],F=[],wt=[],plain=[],peak=0,nfail=0)
    for n in names:
        d=json.load(open(G/'evals'/f'{n}__{pool}.json'))
        if ids is not None: d=[r for r in d if r['id'] in ids]
        out['nfail']+=sum(1 for r in d if r.get('ate') is None)
        ok=[r for r in d if r.get('ate') is not None]
        for c,k in (('room','R'),('warehouse','W'),('forest','F')): out[k].append(st.mean(r['ate'] for r in ok if r['setting_class']==c))
        out['wt'].append(swm(ok));out['plain'].append(st.mean(r['ate'] for r in ok))
        out['peak']=max(out['peak'],max((r.get('peak') or 0) for r in d)/1e6)
    return {k:(st.mean(v) if isinstance(v,list) else v) for k,v in out.items()}
def run_cfg(name,p,reps=(0,1,2),pool_name='val749',twin=True):
    """build reps; eval twin_72 + val749; returns eval names"""
    import shutil
    names=[]
    for k in reps:
        q=dict(p);q['PIXEL_STD']=p['PIXEL_STD']*[1,1.01,0.99][k]
        tag=f's2_{name}_r{k}';w=lib.build(tag,lib.S/'tav_s1.c',lib.BASE2+' '+defs(q))
        d=S2/'builds'/tag;d.mkdir(parents=True,exist_ok=True)
        shutil.copy(w,d/'solution.wasm');(d/'flags.txt').write_text(lib.BASE2+' '+defs(q)+'\n')
        n=f'st_{tag}'
        if twin: lib.evalpool(n,w,lib.ST/'pools/v2_72',cleanup=False)
        if pool_name: lib.evalpool(n,w,G/'pools'/pool_name,cleanup=True)
        else: shutil.rmtree(lib.S/'jitcache'/lib.sha(w),ignore_errors=True)
        names.append(n)
    return names
