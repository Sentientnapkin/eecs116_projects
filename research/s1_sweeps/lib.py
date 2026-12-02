import os,sys,subprocess,shutil,hashlib,json,time
from pathlib import Path
R=Path('/data/backups/rganapa/Sebastian/eecs116_projects/research');S=R/'s1_sweeps';ST=R/'server_twin'
TC=Path('/data/backups/rganapa/Sebastian/tmp/viobench-toolchain');NAT=Path('/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native')
CM=R/'single_model/linejac/CMakeLists.txt'
BASEF="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0 GOV_B=3.8e6 DETECT_MIN_SCORE=100"
PY='/data/backups/rganapa/Sebastian/venv-teacher/bin/python'
G=Path('/data/backups/rganapa/Sebastian/gen3')
def load1(): return float(open('/proc/loadavg').read().split()[0])
def build(tag,src,defs,keep=False):
    """defs: string like 'A=1 B=2' or flags; returns wasm path"""
    w=S/'builds'/tag;
    if w.exists(): shutil.rmtree(w)
    (w/'src').mkdir(parents=True);shutil.copy(src,w/'src/solution.c');shutil.copy(CM,w/'src/CMakeLists.txt')
    fl=' '.join(d if d.startswith('-') else '-D'+d for d in defs.split())
    for c in (['cmake','-S',str(w/'src'),'-B',str(w/'bd'),f'-DCMAKE_TOOLCHAIN_FILE={TC}/wasi-sdk/share/cmake/wasi-sdk-p1.cmake',f'-DVIOBENCH_NATIVE_DIR={NAT}',f'-DCMAKE_C_FLAGS={fl}'],['cmake','--build',str(w/'bd')]):
        p=subprocess.run(c,capture_output=True,text=True)
        if p.returncode: raise RuntimeError((p.stdout+p.stderr)[-1500:])
    o=w/'solution.wasm';shutil.copy(w/'bd/solution.wasm',o)
    shutil.rmtree(w/'bd');shutil.rmtree(w/'src')
    (w/'flags.txt').write_text(defs+'\n')
    return o
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def evalpool(name,wasm,pool,workers=None,cleanup=True,limit=150,whi=30):
    """gen3/evalpool.py with JIT cache off /dev/shm (full). workers=None: load-gated start (shared flock, 45 s spacing), workers adapt to keep 1-min load < limit."""
    import fcntl
    env=dict(os.environ,TMPDIR='/tmp',HF_HOME='/data/backups/rganapa/Sebastian/tmp/hf',HF_DATASETS_CACHE='/data/backups/rganapa/Sebastian/tmp/hf',
             VIOBENCH_SHARED_CACHE=str(S/'jitcache'/sha(wasm)))
    (S/'jitcache').mkdir(exist_ok=True)
    with open(S/'start.lock','a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        nw=workers
        while nw is None:
            nw=int(min(whi,limit-load1()-4))
            if nw<10: nw=None;time.sleep(30)
        pr=subprocess.Popen([PY,'-B','evalpool.py',name,str(wasm),str(pool),str(nw)],cwd=G,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        time.sleep((6 if load1()<100 else 40) if workers is None else 0)
    out=pr.communicate()[0]
    if cleanup:
        shutil.rmtree(G/'evals'/name,ignore_errors=True);shutil.rmtree(S/'jitcache'/sha(wasm),ignore_errors=True)
    return out[-400:]

BASE2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0"
def wait_load(maxl,sleep=30):
    while load1()>maxl: time.sleep(sleep)
def workers_for(budget=150,lo=10,hi=34,reserve=4):
    return int(min(hi,max(0,budget-load1()-reserve)))
def score(tag,pool='v2_72',reps=(0,)):
    """twin_72 calibrated mean etc. for evals st_<tag>_r{k}__<pool>.json"""
    cwd=os.getcwd();os.chdir(ST);sys.path.insert(0,str(ST))
    try:
        import twin_score3 as T3
        s=T3.T.stats(tag)
        if not s: return None
        f=T3.f;cal=(12*s['R']*f[0]+6*s['W']*f[1]+6*s['F']*f[2])/24
        return dict(cal=cal,tail5=s['tail5'],raw=s['mean'],R=s['R'],W=s['W'],F=s['F'],peakL=s['peakM'],peakS=s['peakM']*T3.FUEL,gain=T3.T.SL.gain(s['peakM']*1e6*T3.FUEL,cal),reps=s['reps'])
    finally: os.chdir(cwd)
def nfail(name,pool='v2_72'):
    d=json.load(open(G/'evals'/f'{name}__{pool}.json'));return sum(1 for r in d if r.get('ate') is None)

def score_gain(cal,peakS):
    cwd=os.getcwd();os.chdir(ST);sys.path.insert(0,str(ST))
    try:
        import twin_score3 as T3;return T3.T.SL.gain(peakS*1e6,cal)
    finally: os.chdir(cwd)
