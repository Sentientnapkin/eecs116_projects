#!/usr/bin/env python3
"""Generate isolated synchronous sliding-window smallA2 source arm."""
from pathlib import Path
import sys
F=Path(__file__).resolve().parent
period=int(sys.argv[1]) if len(sys.argv)>1 else 1
corr=float(sys.argv[2]) if len(sys.argv)>2 else 1.0
assert period in (1,5,10)
assert corr>=1
src=Path('/data/backups/rganapa/Sebastian/gen3/agents/anchors/base_sn.c')
s=src.read_text()
# Sliding frame/IMU context ring. Each window is a fresh synchronous 9-step SN invocation.
insert='''
#ifndef FREQ_SLIDE
#define FREQ_SLIDE 1
#endif
#ifndef FREQ_SLIDE_PERIOD
#define FREQ_SLIDE_PERIOD 1
#endif
#ifndef FREQ_SLIDE_CORR
#define FREQ_SLIDE_CORR 1.0
#endif
#if FREQ_SLIDE
#define FREQ_RING 6
static float freq_gray[FREQ_RING][3300];
static double freq_R[FREQ_RING][9], freq_V[FREQ_RING][3], freq_fm[FREQ_RING][3], freq_gm[FREQ_RING][3], freq_ts[FREQ_RING];
static double freq_Rcum[9], freq_Vcum[3], freq_tprev;
static int freq_have_row, freq_index=-1, freq_due, freq_has_prediction, freq_trigger;
static double freq_launch_t, freq_source_t;
static int freq_window_id;
static void freq_capture(const uint8_t *frame, const double *imu, int n, double t, int reset) {
    if (reset) {
        freq_index=-1; freq_have_row=0; freq_tprev=0; freq_has_prediction=0;
        memset(freq_Rcum,0,sizeof freq_Rcum); freq_Rcum[0]=freq_Rcum[4]=freq_Rcum[8]=1;
        memset(freq_Vcum,0,sizeof freq_Vcum);
    }
    int slot=(++freq_index)%FREQ_RING;
    double fs[3]={0,0,0}, gs[3]={0,0,0};
    for(int r=0;r<n;r++) {
        const double *row=imu+7*r; double dt=freq_have_row ? row[0]-freq_tprev : 0.005;
        double w[3]={row[4]*dt,row[5]*dt,row[6]*dt}, dR[9], Rn[9];
        freq_have_row=1; freq_tprev=row[0]; lc_exp(w,dR); m3mul(freq_Rcum,dR,Rn); memcpy(freq_Rcum,Rn,sizeof Rn);
        for(int i=0;i<3;i++) { freq_Vcum[i]+=(freq_Rcum[3*i]*row[1]+freq_Rcum[3*i+1]*row[2]+freq_Rcum[3*i+2]*row[3])*dt; fs[i]+=row[1+i]; gs[i]+=row[4+i]; }
    }
    for(int i=0;i<3;i++) { freq_fm[slot][i]=n?fs[i]/n:0; freq_gm[slot][i]=n?gs[i]/n:0; freq_V[slot][i]=freq_Vcum[i]; }
    memcpy(freq_R[slot],freq_Rcum,sizeof freq_Rcum); freq_ts[slot]=t; sn_gray(frame,freq_gray[slot]);
    freq_due=(freq_index>=LC_K && ((freq_index-LC_K)%FREQ_SLIDE_PERIOD)==0);
}
static void freq_prepare_endpoint(void) {
    if(!freq_due) return;
    if(freq_has_prediction) {
        tc_lcscale=(float)((freq_trigger ? TC_RE_SCALE : LV_PSCALE)*FREQ_SLIDE_CORR); tc_lcfloor=(float)TC_RE_FLOOR; tc_nanch++;
        for(int i=0;i<3;i++) Pm[(V+i)*MAXD+V+i]+=TC_INFL_V*TC_INFL_V;
    }
    memcpy(lc_Rf5,R,sizeof lc_Rf5); memcpy(lc_vf5,vel,sizeof lc_vf5);
    memcpy(vk_nom,vel,sizeof vk_nom);
    for(int i=0;i<3;i++) memcpy(Pm+(VK+i)*MAXD,Pm+(V+i)*MAXD,D*sizeof(double));
    for(int j=0;j<D;j++) for(int i=0;i<3;i++) Pm[j*MAXD+VK+i]=Pm[(VK+i)*MAXD+j];
    for(int i=0;i<3;i++) for(int k=0;k<3;k++) Pm[(VK+i)*MAXD+VK+k]=Pm[(V+i)*MAXD+V+k];
    freq_source_t=freq_ts[(freq_index-LC_K)%FREQ_RING];
    freq_launch_t=freq_ts[freq_index%FREQ_RING]; freq_window_id++;
#ifdef SLIDE_TRACE
    fprintf(stderr,"SLIDE event=launch id=%d window_start_s=%.6f endpoint_arrival_s=%.6f target_s=%.6f endpoint=%d\\n",
            freq_window_id,freq_source_t,freq_launch_t,freq_launch_t,freq_index);
#endif
}
static int freq_run_window(void) {
    if(!freq_due) return 1;
    int a=(freq_index-LC_K)%FREQ_RING, b=freq_index%FREQ_RING;
    memcpy(sn_g0,freq_gray[a],sizeof sn_g0); memcpy(sn_g5,freq_gray[b],sizeof sn_g5);
    memcpy(lc_Rs,freq_R[a],sizeof lc_Rs); memcpy(lc_R5,freq_R[b],sizeof lc_R5);
    memcpy(lc_Vs,freq_V[a],sizeof lc_Vs); memcpy(lc_V5,freq_V[b],sizeof lc_V5);
    memcpy(lc_fm[0],freq_fm[a],sizeof lc_fm[0]); memcpy(lc_gm[0],freq_gm[a],sizeof lc_gm[0]);
    memcpy(lc_fm[1],freq_fm[b],sizeof lc_fm[1]); memcpy(lc_gm[1],freq_gm[b],sizeof lc_gm[1]);
    /* Reuse one runtime only after explicitly clearing every inference scratch buffer. */
    memset(sn_x1,0,sizeof sn_x1); memset(sn_mk,0,sizeof sn_mk);
    memset(sn_a0,0,sizeof sn_a0); memset(sn_a1,0,sizeof sn_a1);
    memset(sn_a2,0,sizeof sn_a2); memset(sn_a3,0,sizeof sn_a3);
    memset(sn_hin,0,sizeof sn_hin); memset(sn_h,0,sizeof sn_h);
    memset(sn_out,0,sizeof sn_out); sn_s0=sn_q0=sn_s1=sn_q1=sn_cnt=0;
    ns_have5=1; ns_pos=0; lc_active=1; lc_applied=0; lc_next=0; lc_frame=freq_index;
    for(int k=0;k<SN_STEPS;k++) if(!sn_do(k)) return 0;
#ifdef SLIDE_TRACE
    fprintf(stderr,"SLIDE event=complete id=%d completion_arrival_s=%.6f measurement_target_s=%.6f endpoint=%d updates=%d mu=%.6f,%.6f,%.6f\\n",
            freq_window_id,freq_launch_t,freq_launch_t,freq_index,lc_applied?1:0,lc_out[6],lc_out[7],lc_out[8]);
#endif
    freq_has_prediction=1;
    return lc_applied && lc_next>=6;
}
#endif
'''
# Insert after SN functions and covariance macros are defined.
anchor='#ifndef TC_PV_THR\n#define TC_PV_THR'
assert anchor in s
idx=s.rfind(anchor)
s=s[:idx]+insert+'\n'+s[idx:]
# Keep the existing startup initialization and priors, then seed the independent ring.
needle='        lc_begin(frame, imu, imu_count);\n        if (!LC_START_EN)'
assert needle in s
s=s.replace(needle,'        lc_begin(frame, imu, imu_count);\n#if FREQ_SLIDE\n        freq_capture(frame, imu, imu_count, t, 1);\n#endif\n        if (!LC_START_EN)',1)
# Replace the complete baseline reanchor/pipeline block only in this arm.
start='    if (tc_fire && imu_count) {\n#if LV_PERIOD > 0'
pos=s.index(start,s.index('int32_t step('))
end_marker='    tc_began = 0;'
end=s.index(end_marker,pos)+len(end_marker)
old=s[pos:end]
newblock='''#if FREQ_SLIDE
    freq_trigger=(tc_fire>=1 && tc_fire<=5) ? tc_fire : 0;
    freq_capture(frame,imu,imu_count,t,0); lc_frame=freq_index;
    if(freq_trigger) freq_due=1;
    tc_fire=0;
    if(freq_due) freq_prepare_endpoint();
#if MAP_MODE && TC_MAPFLUSH
    if(freq_trigger) for(int k=0;k<MAP_N;k++) mp[k].valid=0;
#endif
    tc_rows=0; vision(frame);
    if(freq_due && !freq_run_window()) return VIOBENCH_STATUS_ERROR;
    tc_began=0;
#else
'''+old+'''\n#endif'''
s=s[:pos]+newblock+s[end:]
# Set frequency-specific presentation and save source.
out=F/'builds'/f's1freq_slide_p{period}_c{corr:g}'/'src';out.mkdir(parents=True,exist_ok=True)
(out/'solution.c').write_text(s)
cmake=Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/single_model/linejac/CMakeLists.txt')
import shutil
shutil.copy(cmake,out/'CMakeLists.txt')
print(out/'solution.c')
