#!/usr/bin/env python3
"""Summarize the completed current-translation measurement diagnostics."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATUS = HERE / 'status.json'


def pearson(x, y):
    if len(x) < 2: return None
    mx, my = sum(x)/len(x), sum(y)/len(y)
    vx = sum((q-mx)**2 for q in x); vy = sum((q-my)**2 for q in y)
    if vx <= 0 or vy <= 0: return None
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/math.sqrt(vx*vy)


def main():
    st = json.loads(STATUS.read_text())
    if st.get('status') != 'complete':
        raise SystemExit(f"status is {st.get('status')}, waiting for all arms")
    results = {}
    for arm, data in st['arms'].items():
        events_by_episode = data['diagnostics']['episodes']
        scales, residuals, normalized, lag0, lag1 = [], [[],[],[]], [[],[],[]], [[],[],[]], [[],[],[]]
        for episode in events_by_episode:
            events = episode['events']
            scales.extend(e['actual_scale'] for e in events)
            for i in range(3):
                series = [e['actual_residual_noise_m'][i] for e in events]
                sigmas = [e['assumed_sigma_m'] for e in events]
                residuals[i].extend(series)
                norm = [x/s if s else 0.0 for x,s in zip(series,sigmas)]
                normalized[i].extend(norm)
                lag0[i].extend(norm[:-1]); lag1[i].extend(norm[1:])
        empirical = [pearson(lag0[i],lag1[i]) for i in range(3)]
        rms = [math.sqrt(sum(x*x for x in axis)/len(axis)) if axis else 0.0 for axis in residuals]
        results[arm] = {
            'n_flights': data['n'], 'mean_ate': data['mean_ate'],
            'baseline_mean_ate': data['baseline_mean_ate'],
            'paired_delta_mean': data['paired_delta_mean'],
            'attempt_count': data['diagnostics']['attempted'],
            'bad_clone_map': data['diagnostics']['bad_clone_map'],
            'actual_scale_values': sorted(set(scales)),
            'actual_additive_noise_rms_m_by_axis': rms,
            'standardized_with_assumed_sigma': True,
            'empirical_lag1_correlation_by_axis': empirical,
            'empirical_lag1_correlation_mean': sum(x for x in empirical if x is not None)/len([x for x in empirical if x is not None]) if any(x is not None for x in empirical) else None,
            'theoretical_AR_rho_at_event_interval_0.5s': math.exp(-0.5) if arm == 'ar1_tau1' else (0.0 if arm == 'white05' else None),
            'schedule_pair_changes': sum(bool(v['changed']) for v in data['schedule_pair_changes_due_to_feedback'].values()),
        }
    white = st['arms']['white05']['paired_deltas']
    ar = st['arms']['ar1_tau1']['paired_deltas']
    if set(white) != set(ar): raise RuntimeError('white/AR episode pairing mismatch')
    matched_corr_effect = [ar[e]-white[e] for e in white]
    results['matched_white05_vs_ar1_tau1'] = {
        'n': len(matched_corr_effect),
        'ar1_minus_white_mean_ate': sum(matched_corr_effect)/len(matched_corr_effect),
        'per_episode_ar1_minus_white_ate': dict(zip(white, matched_corr_effect)),
        'same_assumed_covariance': True,
    }
    (HERE / 'correlation_summary.json').write_text(json.dumps(results, indent=2, sort_keys=True)+'\n')
    lines = [
        '# Translation measurement bias and correlation diagnostic', '',
        'GT-only diagnostic on the cached 24-flight screen cohort. It does not make a learned-accuracy or promotion claim.', '',
        'All arms use current relative-body-translation truth with OR_RT_EV=10 and OR_RT_SPAN=10. Fixed-scale arms add no stochastic measurement noise. White 5% and AR(1) tau=1 s share the same assumed diagonal event covariance: sigma = 0.05 × true displacement norm + 0.002 m per axis.', '',
        '| Arm | Mean ATE | Paired delta vs cached baseline | Attempts | Clone map errors | Actual scale | Std lag-1 corr mean | Expected lag-1 | Pair-age changes |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for arm, x in results.items():
        if arm == 'matched_white05_vs_ar1_tau1': continue
        scale = ', '.join(f'{v:+.0%}' for v in x['actual_scale_values']) if x['actual_scale_values'] else 'none'
        corr = x['empirical_lag1_correlation_mean']
        theory = x['theoretical_AR_rho_at_event_interval_0.5s']
        lines.append(f"| {arm} | {x['mean_ate']:.6f} | {x['paired_delta_mean']:+.6f} | {x['attempt_count']} | {x['bad_clone_map']} | {scale} | {'—' if corr is None else f'{corr:.3f}'} | {'—' if theory is None else f'{theory:.3f}'} | {x['schedule_pair_changes']} |")
    lines += ['', 'The correlation statistic is computed per axis from event residuals divided by the assumed event sigma, then pooled across flight-local adjacent measurement events. The theoretical AR(1) correlation uses the 0.5 s interval implied by 10 frames at 0.05 s/frame.', '', 'Per-flight event noise, event time, actual selected clone age, and attempt count are preserved in `status.json`. Exact active-off identity and original baseline immutability are recorded there as well.', '']
    match = results['matched_white05_vs_ar1_tau1']
    lines[-1:-1] = [f"With matched assumed covariance and episode pairing, AR(1) minus white 5% mean ATE was {match['ar1_minus_white_mean_ate']:+.6f} across {match['n']} flights.", '']
    (HERE / 'RESULTS.md').write_text('\n'.join(lines))


if __name__ == '__main__': main()
