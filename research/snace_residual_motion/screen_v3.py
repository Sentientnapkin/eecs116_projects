#!/usr/bin/env python3
"""Durable Step 3 screen, gated on immutable exporter receipt. No confirmation data."""
import argparse, fcntl, hashlib, json, os, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import torch

BASE=Path(__file__).resolve().parent; DATA=BASE/'dataset'
EXPORT=Path(os.environ.get('V3_DATA_ROOT', DATA)).resolve()
OUT=Path(os.environ.get('V3_RUN_ROOT', BASE/'pilot_runs_v3')).resolve()
sys.path[:0]=[str(BASE/'learning'),str(BASE/'integration')]
from core import FlightDataset, error_ref, horizon_errors
from eval_val16 import load_model
from closed_loop_val90 import predict_residuals

def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True); q=p.with_suffix('.tmp'); q.write_text(json.dumps(obj,indent=2)+'\n'); q.replace(p)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def gate():
    receipt=EXPORT/'v3_ready.json'; manifest=EXPORT/'post_a2_manifest_v3.json'
    if not receipt.exists() or not manifest.exists(): return None
    r=json.loads(receipt.read_text()); m=json.loads(manifest.read_text())
    if not r.get('pass') or r.get('manifest_sha256')!=digest(manifest) or r.get('train_count')!=384 or r.get('val_count')!=82: raise ValueError('invalid exporter receipt')
    if len(m['train'])!=384 or len(m['val90'])!=82: raise ValueError('wrong manifest size')
    paths=[Path(p) if Path(p).is_absolute() else EXPORT/p for split in ('train','val90') for p in m[split]]
    if len({str(p.resolve()) for p in paths})!=466 or not all(p.is_file() for p in paths): raise ValueError('duplicate or absent shards')
    return manifest

def assess(ckpt, manifest):
    ck,model=load_model(ckpt); m=json.loads(manifest.read_text()); rows=json.loads((DATA/'val90_manifest.json').read_text())['val']; env={r['id']:r['environment'] for r in rows}
    schema=json.loads((EXPORT/'v3_features.json').read_text()); print('schema keys',list(schema),flush=True)
    # Locate win_used by exact exported feature name, including log-scaled form.
    def pairs(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if isinstance(v,int): yield k,v
                elif isinstance(v,(dict,list)): yield from pairs(v)
        elif isinstance(x,list):
            for i,v in enumerate(x):
                if isinstance(v,str): yield v,i
                elif isinstance(v,dict) and 'name' in v and 'index' in v: yield v['name'],v['index']
    candidates=[(n,i) for n,i in pairs(schema) if n in ('win_used','log1p_win_used','win_used_log1p')]
    if not candidates: raise ValueError('cannot identify win_used feature in v3 schema')
    name,idx=candidates[0]; groups={}; health=[]; per_flight=[]; horizons={str(h):[[],[]] for h in (5.,10.,20.)}
    for p in m['val90']:
        p=Path(p) if Path(p).is_absolute() else EXPORT/p; fid=p.stem; tp=EXPORT/'track_shards_v3/val90'/p.name
        preds=predict_residuals(fid,p,tp,ck,model); pred=np.asarray([x[2] for x in preds],dtype=np.float32)
        with np.load(p,allow_pickle=False) as z:
            x=z['global_features']; norms=np.linalg.norm(pred,axis=1); groups.setdefault(env[fid],[]).extend(norms.tolist()); per_flight.append({'flight':fid,'environment':env[fid],'mean_residual_m':float(np.mean(norms))}); health.extend(zip(x[:,idx].tolist(),norms.tolist()))
            b={k:torch.from_numpy(z[k]).unsqueeze(0) for k in ('anchor_ns','endpoint_ns','prior_body_m','R_anchor_to_ref','gt_delta_ref_m')}
            for h in (5.,10.,20.):
                for j,res in enumerate((torch.zeros_like(torch.from_numpy(pred)).unsqueeze(0),torch.from_numpy(pred).unsqueeze(0))):
                    v=horizon_errors(b,error_ref(b,res),h); horizons[str(h)][j].extend(torch.linalg.vector_norm(v,dim=-1).tolist())
    cut=float(np.median([x[0] for x in health])); low=[n for u,n in health if u<=cut]; high=[n for u,n in health if u>cut]
    scores={h:{'zero':float(np.mean(v[0])), 'model':float(np.mean(v[1])), 'n':len(v[0])} for h,v in horizons.items()}
    result={'horizons':scores,'offline_pass':all(v['model']<v['zero'] for v in scores.values()),'mean_residual_m_by_environment':{k:float(np.mean(v)) for k,v in groups.items()},'health_feature':name,'health_median':cut,'low_health_mean_m':float(np.mean(low)) if low else None,'high_health_mean_m':float(np.mean(high)) if high else None,'sensitivity_requires_review':True, 'per_flight':per_flight}
    means=result['mean_residual_m_by_environment']
    weak=np.mean([means['forest'],means['warehouse']])
    result['mean_residual_m']=float(np.mean([n for _,n in health])); result['flat_collapse']=result['mean_residual_m']<.001
    result['qualitative_weak_exceeds_room']=bool(weak > means['room']); result['qualitative_low_exceeds_high']=bool(low and high and np.mean(low) > np.mean(high))
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cpu'); p.add_argument('--wait',action='store_true'); p.add_argument('--workers',type=int,default=2); p.add_argument('--gpu',type=int,default=3); p.add_argument('--kinds', nargs='+', choices=('mlp','gru','tcn','set'), default=('mlp','gru','tcn','set')); a=p.parse_args()
    os.environ.update(TMPDIR='/tmp',HF_HOME='/data/backups/rganapa/Sebastian/tmp/hf',HF_DATASETS_CACHE='/data/backups/rganapa/Sebastian/tmp/hf',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'); torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    while not (manifest:=gate()):
        for status in ('v3_val90_status.json','v3_train384_status.json','v3_finalize_status.json'):
            path=EXPORT/status
            if path.exists() and json.loads(path.read_text()).get('exit_code') not in (None,0): raise RuntimeError(f'upstream export failed: {path}')
        save(OUT/'status.json',{'phase':'waiting_for_export_receipt'})
        if not a.wait: print('Waiting for v3_ready.json'); return
        time.sleep(30)
    frozen=OUT/'manifest.json'; incoming=json.loads(manifest.read_text())
    if frozen.exists() and json.loads(frozen.read_text())!=incoming: raise ValueError('frozen manifest changed')
    if not frozen.exists(): save(frozen,incoming)
    # Keep original manifest for relative-path resolution; its digest remains gated on each job.
    for kind in a.kinds:
      for bias in (.05,.20):
        if gate()!=manifest or json.loads(frozen.read_text())!=json.loads(manifest.read_text()): raise ValueError('manifest changed')
        name=f'{kind}_b{int(bias*100):02d}'; folder=OUT/name; folder.mkdir(exist_ok=True)
        save(OUT/'status.json',{'phase':'training','job':name})
        model=BASE/('global_models' if kind=='mlp' else 'visual_temporal')/'models.py'
        cmd=[sys.executable,str(BASE/'learning/train.py'),'--manifest',str(manifest),'--model-file',str(model),'--kind',kind,'--out',str(folder),'--epochs','25','--sequence-length','80','--stride','20','--horizons','1,2,5,10,20','--bias-weight',str(bias),'--batch-size','8','--workers','0','--hidden-dim',str(64 if kind in ('mlp','gru','set') else 32),'--lr','0.001','--weight-decay','0.0001','--cosine','--max-residual-m','0.15','--empirical-scales','--device',a.device]
        if kind=='set': cmd+=['--pool-max','--track-root',str(EXPORT/'track_shards_v3')]
        checkpoint=folder/'checkpoint.pt'; state=torch.load(checkpoint,map_location='cpu',weights_only=False) if checkpoint.exists() else None
        if state and state['epoch']<25: cmd+=['--resume']
        if not state or state['epoch']<25:
            with (folder/'train.log').open('a') as f: subprocess.run(['bash',str(BASE/'gpu_slot.sh'),str(a.gpu),'0','--']+cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        report=folder/'offline.json'
        if not report.exists(): save(report,assess(folder/'best_checkpoint.pt',manifest))
        result=json.loads(report.read_text())
        if result['offline_pass']:
            # Native includes must be staged outside /dev/shm by the launcher.
            if not os.environ.get('VIOBENCH_NATIVE_DIR') or '/dev/shm' in os.environ['VIOBENCH_NATIVE_DIR']: raise ValueError('set VIOBENCH_NATIVE_DIR outside /dev/shm')
            save(OUT/'status.json',{'phase':'closed_loop','job':name})
            run_name='v3_'+name+'_'+digest(folder/'best_checkpoint.pt')[:12]+'_'+digest(manifest)[:12]
            cmd=[sys.executable,str(BASE/'integration/closed_loop_val90.py'),str(folder/'best_checkpoint.pt'),'--name',run_name,'--output-offset','--alpha-p','1','--shards-dir',str(EXPORT/'post_a2_shards_v3/val90'),'--track-dir',str(EXPORT/'track_shards_v3/val90'),'--zero-gate-n','82','--workers',str(a.workers)]
            with (folder/'closed_loop.log').open('a') as f: subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
            summary=json.loads((BASE/'integration/closed_loop_val90'/run_name/'summary.json').read_text())
            all_=summary['all']; e=summary['environments']
            decision={'pass':bool(summary['zero_ctrl_identical_to_off'] and all_['flights']==82 and all_['model_mean_m']<.515 and e['room']['model_mean_m']<=.2803 and e['forest']['model_mean_m']<e['forest']['off_mean_m'] and e['warehouse']['model_mean_m']<e['warehouse']['off_mean_m'] and all_['improved']/82>=.55 and all_['model_p95_m']<=all_['off_p95_m'] and not result['flat_collapse']), 'sensitivity_review_required':True, 'summary':str(BASE/'integration/closed_loop_val90'/run_name/'summary.json')}
            save(folder/'decision.json',decision)
    save(OUT/'status.json',{'phase':'complete'})
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with (OUT/'screen.lock').open('w') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: sys.exit('screen already running')
        try: main()
        except Exception as exc:
            save(OUT/'status.json',{'phase':'failed','error':str(exc),'traceback':traceback.format_exc()})
            raise

