#!/usr/bin/env python3
"""Metric/origin sanity controls only. No inference model or hidden evaluation."""
import argparse, hashlib, importlib, json, sys, tempfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from research import wasm_eval as W
from viobench.tools.runner.score import write_estimates,load_estimates


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workspace',type=Path,default=ROOT.parent/'gen3')
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();g=a.workspace
    panels=[]
    for scene in ('ro','wa','fo'):
        for f in sorted((g/'pools/v3val').glob(f's3v3va-{scene}-*.zip')):
            if f.exists():panels.append(f)
            if sum(f'-{scene}-' in p.name for p in panels)==4:break
    rows=[]
    for p in panels:
        ep=W.read_episode(p,frames='none');gt=ep.ground_truth_state()
        exact=W.evaluate_trajectory(gt,gt.copy(),ep.frame_times)
        # The official text writer rounds to 9 significant digits.
        with tempfile.TemporaryDirectory(prefix='vio-zero-control-') as d:
            write_estimates(d,ep.frame_times,gt)
            rd=load_estimates(Path(d)/'estimate.tum',ep.frame_times)
        disk=W.evaluate_trajectory(gt,rd,ep.frame_times)
        positions_only=gt.copy();positions_only[:,3:7]=[0,0,0,1]
        pos=W.evaluate_trajectory(gt,positions_only,ep.frame_times)
        row={'id':p.stem,'scene':p.stem.split('-')[1],
             'exact_state_ate_m':exact.ate_rmse,'exact_rotation_rmse_rad':exact.rotation_rmse,
             'serialized_9g_ate_m':disk.ate_rmse,'filled_frames':disk.filled_frames,
             'true_position_identity_orientation_ate_m':pos.ate_rmse,
             'true_position_identity_orientation_rotation_rmse_rad':pos.rotation_rmse,
             'initial_origin_residual_m':float(np.linalg.norm(gt[0,:3]))}
        # Output-only orientation replacement must leave position ATE unchanged.
        matches=sorted((g/'evals/an_snace6e1/v3val').glob(f'*/{p.stem}/report/logs/*/estimate.tum'))
        if matches:
            est=load_estimates(matches[0],ep.frame_times)
            m0=W.evaluate_trajectory(gt,est,ep.frame_times)
            est[:,3:7]=gt[:,3:7]
            mo=W.evaluate_trajectory(gt,est,ep.frame_times)
            row.update(baseline_ate_m=m0.ate_rmse,output_only_true_orientation_ate_m=mo.ate_rmse)
        rows.append(row)
    assert len(rows)==12, len(rows)
    assert max(x['exact_state_ate_m'] for x in rows)<1e-10
    assert all(x['filled_frames']==0 for x in rows)
    assert max(x['serialized_9g_ate_m'] for x in rows)<1e-5
    assert max(x['true_position_identity_orientation_ate_m'] for x in rows)<1e-10
    for x in rows:
        if 'baseline_ate_m' in x:assert abs(x['baseline_ate_m']-x['output_only_true_orientation_ate_m'])<1e-10
    met=importlib.import_module(W.evaluate_trajectory.__module__)
    path=Path(met.__file__)
    out={'status':'pass','purpose':'GT scorer/origin controls; not a deployable estimator or fusion test',
         'evaluator_metrics_source':str(path),'evaluator_metrics_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
         'n':len(rows),'scene_counts':{s:sum(x['scene']==s for x in rows) for s in ('ro','wa','fo')},
         'max_exact_ate_m':max(x['exact_state_ate_m'] for x in rows),
         'max_serialized_9g_ate_m':max(x['serialized_9g_ate_m'] for x in rows),
         'output_orientation_only_controls_n':sum('baseline_ate_m' in x for x in rows),
         'interpretation':'ATE uses positions. GT orientation improves ATE only through tracking/propagation/fusion, not by merely changing the reported quaternion.',
         'rows':rows}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(a.out)
    print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))

if __name__=='__main__':main()
