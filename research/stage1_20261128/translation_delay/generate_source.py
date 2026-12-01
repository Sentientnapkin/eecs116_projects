"""Generate an isolated fixed-lag relative-translation diagnostic source.

The generated hook creates measurements only when a new clone is added, between
the oldest and newest currently retained clones. Delivery uses those exact clone
IDs; a missing endpoint is counted and dropped. No nearest-age substitution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = Path('/data/backups/rganapa/Sebastian/tmp/stage1_relative_translation.c')
EXPECTED = '8e946e63bf7c9e008bf3e3e68d43978bbada3041c24c3f02d067074e43df8537'

DECLS = r'''
#ifndef S1_RT_DELAY
#define S1_RT_DELAY 0
#endif
static int s1_seen_clone_adds;
static long s1_evt, s1_delivered, s1_missing, s1_queue_overflow, s1_event_age[64];
static double s1_ar[3], s1_last_event_t=-1e9;
typedef struct { int valid, ref_id, cur_id, due_k, age; double z[3], sd; } S1RTEvent;
static S1RTEvent s1_q[16];
'''

HELPERS = r'''
static int s1_clone_slot(int id) {
    for (int c=0;c<nclones;c++) if (clones[c].id==id) return c;
    return -1;
}
static void s1_rt_generate_event(double t) {
    if (nclones < 2) return;
    int a=0, b=nclones-1;
    int ia=clones[a].id, ib=clones[b].id;
    int ka=or_cfr[ia & 1023], kb=or_cfr[ib & 1023];
    if (ka < 0 || kb < 0 || ka >= kb) { s1_missing++; return; }
    double Ra[9], pa[3], Rb[9], pb[3], d[3], z[3];
    or_gt(ka,Ra,pa,0,0,0); or_gt(kb,Rb,pb,0,0,0);
    for(int i=0;i<3;i++) d[i]=pb[i]-pa[i];
    m3tvec(Ra,d,z);
    double nd=sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
    double sd=OR_RT*nd+OR_RT_ABS;
    double dt=s1_last_event_t < -1e8 ? 0 : t-s1_last_event_t;
    double rho=dt>0 ? exp(-dt/OR_TAU) : 0;
    for(int i=0;i<3;i++) { s1_ar[i]=rho*s1_ar[i]+sqrt(1-rho*rho)*or_gauss(); z[i]=z[i]*(1+or_scale)+sd*s1_ar[i]; }
    s1_last_event_t=t;
    int q=-1; for(int i=0;i<16;i++) if(!s1_q[i].valid) { q=i; break; }
    if(q<0) { s1_queue_overflow++; return; }
    s1_q[q].valid=1; s1_q[q].ref_id=ia; s1_q[q].cur_id=ib;
    s1_q[q].due_k=or_k+S1_RT_DELAY; s1_q[q].age=kb-ka; s1_q[q].sd=sd;
    for(int i=0;i<3;i++) s1_q[q].z[i]=z[i];
    s1_evt++;
    fprintf(stderr,"S1RTE %d %d %d %d %d %.9g\n",or_k,ka,kb,s1_q[q].due_k,s1_q[q].age,sd);
}
static void s1_rt_deliver(void) {
    for(int q=0;q<16;q++) if(s1_q[q].valid && s1_q[q].due_k<=or_k) {
        int a=s1_clone_slot(s1_q[q].ref_id), b=s1_clone_slot(s1_q[q].cur_id);
        if(a<0 || b<0) { fprintf(stderr,"S1RTDROP %d %d %d %d\n",or_k,s1_q[q].ref_id,s1_q[q].cur_id,s1_q[q].due_k); s1_missing++; s1_q[q].valid=0; continue; }
        int ka=or_cfr[clones[a].id & 1023], kb=or_cfr[clones[b].id & 1023];
        if(ka<0 || kb<=ka) { fprintf(stderr,"S1RTDROP %d %d %d %d\n",or_k,s1_q[q].ref_id,s1_q[q].cur_id,s1_q[q].due_k); s1_missing++; s1_q[q].valid=0; continue; }
        double d[3], h[3], sk[9], residual[3];
        for(int i=0;i<3;i++) d[i]=clones[b].p[i]-clones[a].p[i];
        m3tvec(clones[a].R,d,h); skew(h,sk);
        memset(or_H,0,sizeof or_H);
        int ca=CORE+6*a, cb=CORE+6*b;
        for(int i=0;i<3;i++) {
            residual[i]=s1_q[q].z[i]-h[i];
            for(int j=0;j<3;j++) {
                or_H[i*MAXD+ca+j]=sk[3*i+j];
                or_H[i*MAXD+ca+3+j]=-clones[a].R[3*j+i];
                or_H[i*MAXD+cb+3+j]= clones[a].R[3*j+i];
            }
        }
        s1_event_age[s1_q[q].age<63?s1_q[q].age:63]++;
        s1_delivered += or_upd(residual,3,s1_q[q].sd);
        fprintf(stderr,"S1RTAPPLY %d %d %d %d %d\n",or_k,s1_q[q].ref_id,s1_q[q].cur_id,ka,kb);
        s1_q[q].valid=0;
    }
}
'''


def make_source(delay: int) -> tuple[str, dict]:
    src = BASE.read_text()
    base_hash = hashlib.sha256(src.encode()).hexdigest()
    if base_hash != EXPECTED:
        raise RuntimeError(f'baseline source hash mismatch: {base_hash}')
    marker = 'static int or_k = -1, or_i = -1, or_cfr[1024];'
    if src.count(marker) != 1:
        raise RuntimeError('unexpected oracle state declaration')
    src = src.replace(marker, marker + DECLS, 1)
    marker = 'static int or_sched(int k, int ev, int t0, int t1)'
    at = src.index(marker)
    src = src[:at] + HELPERS + src[at:]
    # Initialize per-episode event and noise history with the other oracle state.
    marker = 's1_rt_try=s1_rt_ok=s1_rt_bad=0; memset(s1_rt_age,0,sizeof s1_rt_age);'
    assert src.count(marker) == 1
    src = src.replace(marker, marker + ' s1_seen_clone_adds=0; s1_evt=s1_delivered=s1_missing=s1_queue_overflow=0; memset(s1_event_age,0,sizeof s1_event_age); memset(s1_ar,0,sizeof s1_ar); s1_last_event_t=-1e9; memset(s1_q,0,sizeof s1_q);', 1)
    # Replace only the previous current+nearest-clone block with event-time generation
    # and exact-ID fixed-lag delivery. Event creation occurs after vision, so clone
    # endpoints are retained filter states at that raw frame.
    start = src.index('#if OR_RT_ON || OR_DZ_ON\n    if (or_sched(k, OR_RT_EV, OR_RT_EV, 1 << 30)) {')
    end = src.index('\n#if OR_ALT_ON', start)
    replacement = r'''#if OR_RT_ON
    if (s1_seen_clone_adds != or_cadds) { s1_seen_clone_adds=or_cadds; s1_rt_generate_event(t); }
    s1_rt_deliver();
#endif
'''
    src = src[:start] + replacement + src[end:]
    diag = 'fprintf(stderr,"\\nS1RT %ld %ld %ld",s1_rt_try,s1_rt_ok,s1_rt_bad); for(int ai=0;ai<64;ai++) fprintf(stderr," %ld",s1_rt_age[ai]); fprintf(stderr,"\\n");'
    diag_ext = diag + ' int s1_pending=0; for(int sq=0;sq<16;sq++) if(s1_q[sq].valid) { s1_pending++; fprintf(stderr,"S1RTPENDING %d %d %d %d\\n",or_k,s1_q[sq].ref_id,s1_q[sq].cur_id,s1_q[sq].due_k); } fprintf(stderr,"S1RTFIX %ld %ld %ld %ld %d",s1_evt,s1_delivered,s1_missing,s1_queue_overflow,s1_pending); for(int ai=0;ai<64;ai++) fprintf(stderr," %ld",s1_event_age[ai]); fprintf(stderr,"\\n");'
    if src.count(diag) != 1:
        raise RuntimeError('could not locate final diagnostic summary')
    src = src.replace(diag, diag_ext, 1)
    src = src.replace('S1_RT_DELAY 0', f'S1_RT_DELAY {delay}', 1)
    meta = {
        'input_source_sha256': base_hash,
        'delay_frames': delay,
        'frame_period_seconds': 0.05,
        'measurement_event': 'every clone addition after first; exact oldest/newest retained clone IDs at generation time',
        'delivery': 'at or_k + delay; both exact endpoints must still exist as clones; otherwise drop and count',
        'measurement': 'R_ref.T @ (p_current-p_ref), synthesized at event time from local diagnostic GT',
        'noise': 'per-axis scale-free stationary AR(1) unit process with rho=exp(-dt_seconds/OR_TAU), multiplied by current sd; common per-episode multiplicative scale OR_SCALE',
        'filter_assumed_covariance': 'diagonal sd^2 per event, independent axes and events; does not model actual temporal AR covariance',
        'delay_is_not_current_pose_substitution': True,
        'source_sha256': hashlib.sha256(src.encode()).hexdigest(),
    }
    return src, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--delay', type=int, choices=(0, 1, 2, 4), required=True)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    src, meta = make_source(a.delay)
    out = a.output or ROOT / f'source_delay{a.delay}.c'
    out.write_text(src)
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps({'source': str(out), **meta}, indent=2))


if __name__ == '__main__':
    main()
