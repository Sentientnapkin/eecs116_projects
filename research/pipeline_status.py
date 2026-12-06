#!/usr/bin/env python3
"""Read-only compact status for the active VIO research pipelines."""
import json, os
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def read(path):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return {}

def processes():
    found=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            stat=(p/'stat').read_text().split()
            if stat[2]=='Z':continue
            if str(ROOT) in cmd:
                found.append((int(p.name),cmd,False))
            elif 'research/' in cmd and (p/'cwd').resolve(strict=True)==ROOT.parent:
                found.append((int(p.name),cmd,True))
        except (OSError,IndexError):pass
    return found

def main():
    ps=processes();result={}
    definitions=[
        ('translation_full','stage2_translation_full','pipeline_status.json','run_full.py'),
        ('depth_full','stage2_depth_full','pipeline_status.json','run_full.py'),
        ('depth_rolling_render','stage2_depth_full','rolling_render_status.json','rolling_render.py'),
        ('translation_intermediate','stage2_translation_intermediate','launcher_status.json','run_intermediate.py'),
        ('translation_512','stage2_translation_512','launcher_status.json','launch_512.py'),
        ('compact_translation','compact_translation_training','artifacts/status.json','train.py'),
        ('compact_translation_gpu','compact_translation_training','artifacts_gpu3072/status.json','train.py'),
        ('point_depth','point_depth_training','artifacts/status.json','train.py'),
        ('compact_point_depth','point_depth_training','artifacts_compact/status.json','train_compact.py'),
        ('translation_512_evaluation','stage2_translation_512_evaluation','artifacts/watcher_status.json','watch_models.py'),
        ('translation_export','stage2_translation_adapter','artifacts/watcher_status.json','watch_and_predict.sh'),
        ('depth_feature_proxy','stage2_depth_feature_eval','watcher_launcher.json','watch_stages.sh'),
        ('dense_depth_evaluation','stage2_depth_full','dense_evaluation_status.json','evaluate_dense.py')]
    for name,folder,status,script in definitions:
        r=ROOT/folder;d=read(r/status)
        relative=str((r/script).relative_to(ROOT.parent))
        live=[pid for pid,cmd,local in ps
              if (str(r/script) in cmd or (local and relative in cmd))
              and (name!='compact_translation' or 'artifacts_gpu3072' not in cmd)
              and (name!='compact_translation_gpu' or 'artifacts_gpu3072' in cmd)]
        row={'reported_status':d.get('status','not_started'),'live_pids':live}
        for k in ('phase','error','exit_code','completed_stages','row_count'):
            if k in d:row[k]=d[k]
        if name in ('translation_full','depth_full'):
            data=read(r/'data_status.json')
            row['data']={k:data[k] for k in ('status','stage','processed','target_train','target_val','selected_train','retryable_failed_ids') if k in data}
        if name in ('translation_intermediate','translation_512'):
            train=read(r/'artifacts/training_status.json')
            row['training']={k:train[k] for k in ('status','epoch_completed','epochs_requested','best_validation_metric_m','best_epoch','best_checkpoint_sha256') if k in train}
            if 'epochs_requested' not in row['training'] and isinstance(train.get('epochs'),list):
                row['training']['epochs_recorded']=len(train['epochs'])
        if name=='translation_512_evaluation':
            row['models']=d.get('models',{})
        if name=='depth_full':
            row['training']={}
            for stage in ('bootstrap','expanded','full'):
                t=read(r/f'artifacts/{stage}/training_status.json')
                if t:row['training'][stage]={k:t[k] for k in ('status','epoch_completed','epochs_completed','best_validation_abs_rel') if k in t}
        if name=='depth_rolling_render':
            row.update({k:d[k] for k in ('leased_gpus','active_by_gpu','workers_per_gpu',
                                         'eligible_metadata_seen','queued','counts') if k in d})
            if not live and row['reported_status']=='handoff_full_depth':
                row['reported_status']='handed_off'
        if name in ('compact_translation','compact_translation_gpu','point_depth','compact_point_depth'):
            row.update({k:d[k] for k in ('steps','step','max_steps','epoch_index','epochs_target',
                                         'best_epoch','best_val_k5_m','best','parameters','train_flights',
                                         'train_examples','device') if k in d})
        if not d and live:
            row['reported_status']='initializing'
        if d and not live and d.get('status') not in ('complete','completed','finished','failed','blocked','timeout'):
            row['note']='No matching live process found; inspect launcher/log before treating this status as active.'
        result[name]=row
    result['fuel_check']=read(ROOT/'four_direction_loop/imported_r2_check/status.json')
    result['fuel_check']={k:result['fuel_check'][k] for k in ('status','peak_fuel','candidate_sha256','error') if k in result['fuel_check']}
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
