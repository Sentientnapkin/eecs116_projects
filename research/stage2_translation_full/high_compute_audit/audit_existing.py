#!/usr/bin/env python3
"""Read-only paired summary of saved round-4 orientation/velocity oracles."""
import json, hashlib
from pathlib import Path
import numpy as np
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
GEN3=Path('/data/backups/rganapa/Sebastian/gen3')
STRONG=GEN3/'research/round4_20261127/strong'
OUT=ROOT/'research/stage2_translation_full/high_compute_audit/audit_results.json'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def ci(x, seed=116):
    x=np.asarray(x,dtype=float); rng=np.random.default_rng(seed)
    b=np.mean(x[rng.integers(0,len(x),(20000,len(x)))],axis=1)
    return {'n':len(x),'mean':float(x.mean()),'median':float(np.median(x)),'p10_p90':[float(q) for q in np.quantile(x,[.1,.9])],
            'bootstrap_mean_95pct_ci':[float(q) for q in np.quantile(b,[.025,.975])]}
def load_scores(status, split, arm):
    obj=status[split][arm]
    p=Path(obj['score_path']) if obj.get('score_path') else next((STRONG/'runs'/split).glob(arm+'-*/scores.json'))
    d=json.loads(p.read_text())
    rows={r['episode']:r for r in d['rows'] if r.get('ate_full') is not None and not r.get('error') and not r.get('failure')}
    return obj, p, rows

def main():
    st_path=STRONG/'status.json'; st=json.loads(st_path.read_text())
    arms=['r4_strong_anchor','r4_strong_vel','r4_strong_tilt_live','r4_strong_rot_relative_live','r4_strong_fullorient_live','r4_strong_vel_tilt','r4_strong_vel_fullorient','r4_strong_tilt_hard','r4_strong_fullorient_hard','r4_strong_vel_fullorient_hard']
    result={'read_only':True,'source_status_sha256':sha(st_path),'protocol_file':str(STRONG/'ORACLE_DESIGN.md'), 'protocol_text':(STRONG/'ORACLE_DESIGN.md').read_text(),'panels':{},'metric_sanity':{},'other_evidence':{}}
    for split in ('screen','confirm'):
        loaded={}; panel={}
        for arm in arms:
            summary,path,rows=load_scores(st,split,arm); loaded[arm]=rows
            panel[arm]={'count_status':summary.get('count'),'failures_status':summary.get('failures',0),'observed_rows':len(rows),'mean_ate_m':float(np.mean([r['ate_full'] for r in rows.values()])),
                        'score_sha256':sha(path),'wasm_sha256':json.loads(path.read_text())['guest'].get('sha256')}
        baseline=loaded['r4_strong_anchor']; ids=set(baseline)
        if any(set(loaded[a])!=ids for a in arms): raise RuntimeError(f'{split}: arm membership/failures differ')
        contrasts={}
        for name,a,b in [
            ('perfect_velocity_vs_anchor','r4_strong_vel','r4_strong_anchor'),
            ('tilt_live_vs_anchor','r4_strong_tilt_live','r4_strong_anchor'),
            ('relative_rotation_live_vs_anchor','r4_strong_rot_relative_live','r4_strong_anchor'),
            ('full_orientation_live_vs_anchor','r4_strong_fullorient_live','r4_strong_anchor'),
            ('tilt_increment_given_perfect_velocity','r4_strong_vel_tilt','r4_strong_vel'),
            ('full_orientation_increment_over_tilt_given_perfect_velocity','r4_strong_vel_fullorient','r4_strong_vel_tilt'),
            ('hard_full_orientation_vs_anchor','r4_strong_fullorient_hard','r4_strong_anchor'),
            ('hard_vel_full_orientation_vs_vel','r4_strong_vel_fullorient_hard','r4_strong_vel')]:
            # Delta is candidate ATE minus control ATE; negative is improvement.
            contrasts[name]={'candidate':a,'control':b,'paired_delta_candidate_minus_control_m':ci([loaded[a][i]['ate_full']-loaded[b][i]['ate_full'] for i in sorted(ids)])}
        result['panels'][split]={'n':len(ids),'arms':panel,'contrasts':contrasts}
    zpath=GEN3/'research/round4_20261127/zero_control.json'; z=json.loads(zpath.read_text())
    result['metric_sanity']={'source':str(zpath),'source_sha256':sha(zpath),'status':z['status'],'n':z['n'],'scene_counts':z['scene_counts'],
        'max_exact_gt_position_ate_m':z['max_exact_ate_m'],'max_9sig_serialized_gt_ate_m':z['max_serialized_9g_ate_m'],
        'reported_orientation_only_output_change_max_m':max(abs(r['output_only_true_orientation_ate_m']-r['baseline_ate_m']) for r in z['rows']),
        'warning':'ATE scores position only; changing output quaternion does not test orientation-mediated tracking/fusion.'}
    depth=ROOT/'research/round4_20261127/accuracy/status.json'
    if depth.exists(): result['other_evidence']['depth20_screen']=json.loads(depth.read_text())
    stage2=ROOT/'research/stage2_translation_full/pipeline_status.json'
    if stage2.exists(): result['other_evidence']['translation_pipeline_status']=json.loads(stage2.read_text())
    result['other_evidence']['stage2_depth_data_status']=json.loads((ROOT/'research/stage2_depth_data/status.json').read_text())
    OUT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'out':str(OUT),'panels':{s:{'n':p['n'],'contrasts':{k:v['paired_delta_candidate_minus_control_m'] for k,v in p['contrasts'].items()}} for s,p in result['panels'].items()},'metric_sanity':result['metric_sanity']},indent=2))
if __name__=='__main__': main()
