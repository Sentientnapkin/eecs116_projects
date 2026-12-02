"""Sweep B: Optuna TPE over 25 tav.c constants on twin_72 (1 rep), load-gated. usage: python sweepB.py NTRIALS NPAR"""
import sys,os,json,time,threading,traceback
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/s1_sweeps/pylib')
import optuna,lib
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
S=lib.S;POOL=lib.ST/'pools/v2_72'
# name: (kind, lo, hi, base)
P={'DETECT_MIN_SCORE':('log',30,600,100),'PIXEL_STD':('f',.45,.85,.6),'KLT_MIN_EIG':('log',.7,5,2.0),'KLT_MAX_ERR':('f',12,45,25.0),'KLT_ITERS':('i',3,9,5),
 'MAX_CLONES':('i',6,10,8),'MAX_OBS':('i',7,14,10),'MIN_OBS':('i',2,4,3),'AN_DTH':('f',2,8,4.0),'AN_CEF':('i',4,9,6),'CHI2_Z':('f',1.2,2.4,1.645),
 'TRI_MIN_EIG':('log',1e-7,1e-5,1e-6),'GYRO_NOISE':('f',.04,.12,.07),'ACCEL_NOISE':('f',.15,.5,.28),'GYRO_BIAS_WALK':('log',2e-4,2.5e-3,6e-4),
 'ACCEL_BIAS_WALK':('log',3e-4,4e-3,1e-3),'LV_PSCALE':('f',.8,2.5,1.35),'LV_PERIOD':('i',6,20,10),'VVP_SIG':('f',1.5,5,3.0),'EDGE_PIX':('log',.15,.9,.3),
 'EDGE_RMAX':('f',.5,1.5,.8),'MAX_UPDATE_FEATURES':('i',10,32,20),'FC_RMAX':('f',.4,1.2,.6),'GOV_B':('f',3.0e6,4.8e6,3.8e6),'RCM':('f',.8,1.3,1.0)}
FUEL_MAX=5.9
def defs(p):
    d=[]
    for k,v in p.items():
        if k=='RCM': d+=[f'S1_RC1={33.7e3*v:.6g}',f'S1_RC2={0.45e3*v:.6g}']
        else: d.append(f'S1_{k}={v:.8g}' if not isinstance(v,int) else f'S1_{k}={v}')
    return ' '.join(d)
def obj(trial):
    p={}
    for k,(kd,lo,hi,b) in P.items():
        p[k]=trial.suggest_int(k,lo,hi) if kd=='i' else trial.suggest_float(k,lo,hi,log=(kd=='log'))
    tag=f'sB{trial.number:04d}'
    try:
        lib.wait_load(150-25)   # pause when others push load up
        w=lib.build(tag,S/'tav_s1.c',lib.BASE2+' '+defs(p))
        out=lib.evalpool('st_%s_r0'%tag,w,POOL)
        s=lib.score(tag);nf=lib.nfail('st_%s_r0'%tag)
        if s is None: return 50.0
        o=s['cal']+0.25*s['tail5']+(10*nf)+max(0,s['peakS']-FUEL_MAX)*3
        trial.set_user_attr('res',dict(s,nfail=nf,sha=lib.sha(w)[:8]))
        # keep wasm only if promising (<1% disk): delete others
        return o
    except Exception as e:
        trial.set_user_attr('err',str(e)[-300:]);return 50.0
    finally:
        pass
if __name__=='__main__':
    n=int(sys.argv[1]);npar=int(sys.argv[2])
    st=JournalStorage(JournalFileBackend(str(S/'sweepB.journal')))
    study=optuna.create_study(study_name='B',storage=st,load_if_exists=True,direction='minimize',sampler=optuna.samplers.TPESampler(seed=7,multivariate=True,n_startup_trials=40,constant_liar=True))
    if len(study.trials)==0: study.enqueue_trial({k:b for k,(kd,lo,hi,b) in P.items()})
    done=len([t for t in study.trials if t.state.is_finished()])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(obj,n_trials=max(0,n-done),n_jobs=npar)
    json.dump([dict(n=t.number,v=t.value,p=t.params,**t.user_attrs) for t in study.trials],open(S/'sweepB_trials.json','w'))
    open(S/'sweepB.done','w').write('done')
