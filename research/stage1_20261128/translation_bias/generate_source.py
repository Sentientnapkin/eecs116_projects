#!/usr/bin/env python3
"""Generate current-hook translation measurement-bias diagnostics.

The source keeps the screened OR_RT_EV=10 / OR_RT_SPAN=10 scheduler and exact
clone identity checks. Perturbations affect only the relative-body-translation
measurement. This is a diagnostic GT experiment, not a training input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path('/data/backups/rganapa/Sebastian/tmp/stage1_relative_translation.c')
EXPECTED_BASE = '8e946e63bf7c9e008bf3e3e68d43978bbada3041c24c3f02d067074e43df8537'

ARM_SCALE = {
    'scale_m05': -0.05, 'scale_p05': 0.05,
    'scale_m10': -0.10, 'scale_p10': 0.10,
}
ARM_NOISE = {'white05': 'white', 'ar1_tau1': 'ar1'}

DECL = r'''
#ifndef S1_FIXED_SCALE
#define S1_FIXED_SCALE 0.0
#endif
#ifndef S1_NOISE_MODE
#define S1_NOISE_MODE 0
#endif
#ifndef S1_REL_SIGMA
#define S1_REL_SIGMA 0.05
#endif
#ifndef S1_TAU_SECONDS
#define S1_TAU_SECONDS 1.0
#endif
#if OR_RT_ON
static double or_gauss(void);
static double s1_bias_ar[3], s1_bias_last_t[3];
static long s1_bias_evt, s1_bias_try;
static double s1_bias_noise_sum[3], s1_bias_noise_sq[3];
static double s1_bias_actual_scale_sum, s1_bias_actual_scale_sq;
static double s1_bias_nd_sum, s1_bias_sd_sum;
static double s1_bias_age_hist[64];
static double s1_bias_noise(int axis, double sd, double t) {
#if S1_NOISE_MODE == 1
    double dt = s1_bias_last_t[axis] < -1e8 ? 1e9 : t-s1_bias_last_t[axis];
    double rho = dt > 0.0 ? exp(-dt/S1_TAU_SECONDS) : 0.0;
    if (dt > 1e8) rho = 0.0;
    s1_bias_ar[axis] = rho*s1_bias_ar[axis] + sqrt(1.0-rho*rho)*or_gauss();
    s1_bias_last_t[axis] = t;
    return sd*s1_bias_ar[axis];
#elif S1_NOISE_MODE == 2
    return sd*or_gauss();
#else
    (void)axis; (void)sd; (void)t; return 0.0;
#endif
}
#endif
'''


def generate(arm: str) -> tuple[str, dict]:
    if arm not in (*ARM_SCALE, *ARM_NOISE):
        raise ValueError(f'unknown arm {arm}')
    src = BASE.read_text()
    base_hash = hashlib.sha256(src.encode()).hexdigest()
    if base_hash != EXPECTED_BASE:
        raise RuntimeError(f'current baseline source changed: {base_hash}')
    marker = 'static int or_k = -1, or_i = -1, or_cfr[1024];'
    if src.count(marker) != 1:
        raise RuntimeError('unexpected baseline state marker')
    src = src.replace(marker, marker + DECL, 1)

    # Initialize only our added process state in the per-episode init hook.
    marker = 's1_rt_try=s1_rt_ok=s1_rt_bad=0; memset(s1_rt_age,0,sizeof s1_rt_age);'
    if src.count(marker) != 1:
        raise RuntimeError('unexpected baseline initialization marker')
    init = ('\n#if OR_RT_ON\n memset(s1_bias_ar,0,sizeof s1_bias_ar); '
            'for(int s1i=0;s1i<3;s1i++) s1_bias_last_t[s1i]=-1e9; '
            's1_bias_evt=s1_bias_try=0; memset(s1_bias_noise_sum,0,sizeof s1_bias_noise_sum); '
            'memset(s1_bias_noise_sq,0,sizeof s1_bias_noise_sq); '
            's1_bias_actual_scale_sum=s1_bias_actual_scale_sq=s1_bias_nd_sum=s1_bias_sd_sum=0; '
            'memset(s1_bias_age_hist,0,sizeof s1_bias_age_hist);\n#endif\n')
    src = src.replace(marker, marker + init, 1)

    old = 'for (int i = 0; i < 3; i++) z[i] = z[i] * (1 + or_scale) + or_noise(C_RT, i, sd, t);'
    if src.count(old) != 1:
        raise RuntimeError('unexpected RT measurement synthesis marker')
    new = r'''double s1_fixed_scale=S1_FIXED_SCALE;
            double s1_actual_noise[3];
            for (int i=0;i<3;i++) {
                s1_actual_noise[i]=s1_bias_noise(i,S1_REL_SIGMA*nd+OR_RT_ABS,t);
                z[i]=z[i]*(1.0+s1_fixed_scale)+s1_actual_noise[i];
                s1_bias_noise_sum[i]+=s1_actual_noise[i]; s1_bias_noise_sq[i]+=s1_actual_noise[i]*s1_actual_noise[i];
            }
            s1_bias_evt++; s1_bias_nd_sum+=nd; s1_bias_sd_sum+=sd;
            s1_bias_actual_scale_sum+=s1_fixed_scale; s1_bias_actual_scale_sq+=s1_fixed_scale*s1_fixed_scale;
            fprintf(stderr,"S1BIAS_EVT %d %d %d %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n",or_k,kc,or_k-kc,s1_fixed_scale,nd,sd,s1_actual_noise[0],s1_actual_noise[1],s1_actual_noise[2],t);'''
    src = src.replace(old, new, 1)

    # Track actual selected-clone ages alongside the existing hook counters.
    old = 's1_rt_try++; int age=or_k-kc; s1_rt_age[age<63?age:63]++; s1_rt_ok += or_upd(r, 3, sd);'
    if src.count(old) != 1:
        raise RuntimeError('unexpected RT attempt marker')
    src = src.replace(old, 's1_rt_try++; int age=or_k-kc; s1_rt_age[age<63?age:63]++; s1_bias_try++; s1_bias_age_hist[age<63?age:63]++; s1_rt_ok += or_upd(r, 3, sd);', 1)

    # Emit a machine-readable episode summary next to the existing S1RT summary.
    marker = 'fprintf(stderr,"\\nS1RT %ld %ld %ld",s1_rt_try,s1_rt_ok,s1_rt_bad);'
    if src.count(marker) != 1:
        raise RuntimeError('unexpected final diagnostics marker')
    summary = ('#if OR_RT_ON\nfprintf(stderr,"\\nS1BIAS_SUM %ld %ld %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g",'
               's1_bias_evt,s1_bias_try,s1_bias_actual_scale_sum,s1_bias_actual_scale_sq,'
               's1_bias_nd_sum,s1_bias_sd_sum,s1_bias_noise_sum[0],s1_bias_noise_sum[1],s1_bias_noise_sum[2],'
               's1_bias_noise_sq[0],s1_bias_noise_sq[1]); '
               'fprintf(stderr," %.12g",s1_bias_noise_sq[2]); for(int ai=0;ai<64;ai++) '
               'fprintf(stderr," %d",(int)s1_bias_age_hist[ai]); fprintf(stderr,"\\n");\n#endif\n    ')
    src = src.replace(marker, summary + marker, 1)

    scale = ARM_SCALE.get(arm, 0.0)
    mode = {'scale_m05': 0, 'scale_p05': 0, 'scale_m10': 0,
            'scale_p10': 0, 'white05': 2, 'ar1_tau1': 1}[arm]
    meta = {
        'arm': arm,
        'input_source_sha256': base_hash,
        'measurement': 'screened current-hook body-relative translation, R_clone.T @ (p_current-p_clone)',
        'event_schedule': 'existing OR_RT_EV=10 and OR_RT_SPAN=10; original current baseline scheduler',
        'fixed_metric_scale': scale,
        'noise_mode': 'none' if mode == 0 else ('zero-mean 5% relative per-axis AR(1)' if mode == 1 else 'matched white 5% relative per-axis'),
        'noise_sd_actual': '0.05*true_displacement_norm + 0.002 m' if mode else '0 m',
        'filter_assumed_covariance': 'diagonal independent axes and events, sd=0.05*true_displacement_norm+0.002 m in every arm',
        'ar_tau_seconds': 1.0 if mode == 1 else None,
        'ar_process': 'unit stationary Gaussian AR(1), rho=exp(-delta_t_seconds/tau), multiplied by current event sd; axis-specific history',
        'timebase': 'GT event timestamps in seconds, raw frame period 0.05 s; no frame-count tau',
        'deterministic_model_input': True,
        'training_or_model_input_noise': False,
        'source_sha256': hashlib.sha256(src.encode()).hexdigest(),
    }
    return src, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=(*ARM_SCALE, *ARM_NOISE), required=True)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    source, meta = generate(a.arm)
    output = a.output or HERE / f'source_{a.arm}.c'
    output.write_text(source)
    output.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps({'source': str(output), **meta}, indent=2))


if __name__ == '__main__':
    main()
