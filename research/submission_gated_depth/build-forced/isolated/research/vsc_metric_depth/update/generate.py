#!/usr/bin/env python3
"""Generate an isolated optional metric-depth variant of the packaged snace_vsc source."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parents[3]
src=root/'Final Project/classical_vio/snace_vsc/solution.c'
s=src.read_text()
assert hashlib.sha256(s.encode()).hexdigest()=='a2c98f98258878b33ec79cfcc3011b9458c9d4155b409f7e676e9757ba2f6bfc'
def rep(a,b):
 global s
 assert s.count(a)==1,(a[:80],s.count(a))
 s=s.replace(a,b)
rep('static void add_clone(void) {', '''#ifndef METRIC_DEPTH_MODE
#define METRIC_DEPTH_MODE 0 /* 0 off, 1 seed only, 2 weak-geometry recovery, 3 augmented row */
#endif
#ifndef METRIC_DEPTH_SIGMA
#define METRIC_DEPTH_SIGMA 0.10 /* log-Z standard deviation */
#endif
#if METRIC_DEPTH_MODE
#define MD_N (128*96)
static float md_buffer[MD_N], md_clones[MAX_CLONES+1][MD_N];
static int md_id[MAX_CLONES+1];
static int64_t md_stamp = -1;
__attribute__((export_name("depth_buffer"))) float *depth_buffer(void) { return md_buffer; }
__attribute__((export_name("depth_set"))) void depth_set(int64_t t) { md_stamp=t; }
static void md_snapshot(int id) {
 int slot=id%(MAX_CLONES+1); md_id[slot]=md_stamp>=0 ? id+1 : 0;
 if(md_stamp>=0) memcpy(md_clones[slot],md_buffer,sizeof md_buffer);
}
static double md_get(int id,double x,double y) {
 int slot=id%(MAX_CLONES+1); if(md_id[slot]!=id+1) return 0;
 int u=(int)floor((x*fx+cx+0.5)*0.4), v=(int)floor((y*fy+cy+0.5)*0.4);
 if(u<0 || u>=128 || v<0 || v>=96) return 0;
 double z=md_clones[slot][v*128+u]; return isfinite(z)&&z>MIN_DEPTH&&z<MAX_DEPTH ? z : 0;
}
#endif
static void add_clone(void) {''')
rep('    clones[nclones].id = clone_counter++;','''    clones[nclones].id = clone_counter++;
#if METRIC_DEPTH_MODE
    md_snapshot(clones[nclones].id);
#endif''')
rep('    if (lmin < tri_min_eig * lmax) return 0;\n    if (!solve3(A, b, pf)) return 0;', '''    int weak = lmin < tri_min_eig * lmax;
#if METRIC_DEPTH_MODE == 1 || METRIC_DEPTH_MODE == 2
    double zseed=md_get(o->cid[0],o->x[0],o->y[0]);
    if ((METRIC_DEPTH_MODE==1 || weak) && zseed>0) {
        double ray[3]={o->x[0]*zseed,o->y[0]*zseed,zseed}, world[3];
        m3vec(Rwc[0],ray,world); for(int i=0;i<3;i++) pf[i]=pwc[0][i]+world[i];
    } else { if(weak || !solve3(A,b,pf)) return 0; }
#else
    if (weak || !solve3(A,b,pf)) return 0;
#endif''')
rep('#define MAX_ROWS (MAX_BATCH * (2 * MAX_OBS - 3))','#define MAX_ROWS (MAX_BATCH * (2 * MAX_OBS - 3 + (METRIC_DEPTH_MODE == 3)))')
rep('static double Hx[2 * MAX_OBS * MAXD], rr[2 * MAX_OBS], Hf[2 * MAX_OBS * 3];\nstatic double H0P[(2 * MAX_OBS) * MAXD];','static double Hx[(2 * MAX_OBS+1) * MAXD], rr[2 * MAX_OBS+1], Hf[(2 * MAX_OBS+1) * 3];\nstatic double H0P[(2 * MAX_OBS+1) * MAXD];')
rep('    int m = 2 * o.n;\n    double RbcT[9];','''    int m = 2 * o.n;
#if METRIC_DEPTH_MODE == 3
    double md_z=md_get(o.cid[0],o.x[0],o.y[0]);
    if(md_z>0) m++;
#endif
    double RbcT[9];''')
anchor='    int nzc[6 * MAX_OBS], nnz = 0, seen[MAX_CLONES + 1] = {0};'
# unique only in feature_rows scope
idx=s.index('static int feature_rows('); pos=s.index(anchor,idx)
insert='''#if METRIC_DEPTH_MODE == 3
    if(md_z>0) {
        const Clone *c=&clones[ci[0]]; double Rwc[9],pwc[3],d[3],pc[3],u[3],S[9];
        camera_pose(c,Rwc,pwc); for(int i=0;i<3;i++) d[i]=pf[i]-pwc[i]; m3tvec(Rwc,d,pc);
        for(int i=0;i<3;i++) d[i]=pf[i]-c->p[i]; m3tvec(c->R,d,u); skew(u,S);
        const int row=2*o.n, off=CORE+6*ci[0];
        const double w=(PIXEL_STD/fx)/METRIC_DEPTH_SIGMA;
        rr[row]=w*(log(md_z)-log(pc[2]));
        for(int j=0;j<3;j++) {
            double jf=Rwc[3*j+2]/pc[2], jt=0;
            for(int q=0;q<3;q++) jt+=RbcT[6+q]*S[3*q+j]/pc[2];
            Hf[3*row+j]=w*jf; Hx[row*MAXD+off+j]=w*jt;
            Hx[row*MAXD+off+3+j]=-w*jf;
        }
    }
#endif
'''
s=s[:pos]+insert+s[pos:]
# reflectors and gating temporaries sized for the extra row
s=s.replace('v[2 * MAX_OBS];','v[2 * MAX_OBS+1];').replace('double y[2 * MAX_OBS], ry[2 * MAX_OBS];','double y[2 * MAX_OBS+1], ry[2 * MAX_OBS+1];')
out=Path(__file__).with_name('solution.c'); out.write_text(s)
print(out,hashlib.sha256(s.encode()).hexdigest())
