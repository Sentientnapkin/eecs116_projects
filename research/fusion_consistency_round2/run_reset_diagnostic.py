#!/usr/bin/env python3
"""Scoped optional right-error covariance reset on cached displacement updates only."""
import importlib.util, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HARNESS=ROOT/'research/stage2_translation_adapter/fusion_harness.py'
spec=importlib.util.spec_from_file_location('fusion_harness',HARNESS); h=importlib.util.module_from_spec(spec); sys.modules[spec.name]=h; spec.loader.exec_module(h)
original=h.patch_source

PATCH=r'''
/* Round2 diagnostic: exact right-error covariance reset after OR cached update only. */
#if OR_CACHED
static void or_reset_block(int o, const double *d) {
 double a=sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]), J[9]={1,0,0,0,1,0,0,0,1};
 if(a>1e-12) {
  double A[9]={0,-d[2],d[1],d[2],0,-d[0],-d[1],d[0],0};
  double c=(1-cos(a))/(a*a), q=(a-sin(a))/(a*a*a);
  for(int i=0;i<3;i++)for(int j=0;j<3;j++) { double aa=0; for(int k=0;k<3;k++)aa+=A[3*i+k]*A[3*k+j]; J[3*i+j]+=-c*A[3*i+j]+q*aa; }
 }
 /* Left multiply the three rows, then right multiply the corresponding columns. */
 for(int col=0;col<D;col++) { double x[3]={Pm[o*MAXD+col],Pm[(o+1)*MAXD+col],Pm[(o+2)*MAXD+col]}; for(int i=0;i<3;i++) Pm[(o+i)*MAXD+col]=J[3*i]*x[0]+J[3*i+1]*x[1]+J[3*i+2]*x[2]; }
 for(int row=0;row<D;row++) { double x[3]={Pm[row*MAXD+o],Pm[row*MAXD+o+1],Pm[row*MAXD+o+2]}; for(int j=0;j<3;j++) Pm[row*MAXD+o+j]=J[3*j]*x[0]+J[3*j+1]*x[1]+J[3*j+2]*x[2]; }
}
static void or_mat_delta(const double *a,const double *b,double *v) {
 double T[9]; for(int i=0;i<3;i++)for(int j=0;j<3;j++){T[3*i+j]=0;for(int k=0;k<3;k++)T[3*i+j]+=a[3*k+i]*b[3*k+j];}
 double cs=fmax(-1.0,fmin(1.0,(T[0]+T[4]+T[8]-1)*0.5)), ang=acos(cs);
 if(ang<1e-10){v[0]=(T[7]-T[5])*0.5;v[1]=(T[2]-T[6])*0.5;v[2]=(T[3]-T[1])*0.5;}
 else {double q=ang/(2*sin(ang));v[0]=q*(T[7]-T[5]);v[1]=q*(T[2]-T[6]);v[2]=q*(T[3]-T[1]);}
}
#endif
'''
def patched(dst):
    original(dst)
    s=Path(dst).read_text()
    marker='static int or_upd(double *r, int k, double sd) { /* rows in or_H (unscaled), residual r; assumed sd */'
    idx=s.index(marker)
    s=s[:idx]+PATCH+'\n'+s[idx:]
    old='''static int or_upd(double *r, int k, double sd) { /* rows in or_H (unscaled), residual r; assumed sd */
    for (int a = 0; a < k; a++) { r[a] /= sd; for (int j = 0; j < D; j++) or_H[a * MAXD + j] /= sd; }
    upd_reuse = 0;
    return update(r, or_H, k, 1.0, OR_GATE > 0 ? OR_GATE : INFINITY);
}'''
    new='''static int or_upd(double *r, int k, double sd) { /* rows in or_H (unscaled), residual r; assumed sd */
    for (int a = 0; a < k; a++) { r[a] /= sd; for (int j = 0; j < D; j++) or_H[a * MAXD + j] /= sd; }
    upd_reuse = 0;
#if OR_CACHED && CACHED_ON
    double before[MAX_CLONES+2][9]; int nb=nclones; memcpy(before[0],R,sizeof R); memcpy(before[1],R0,sizeof R0);
    for(int c=0;c<nb;c++)memcpy(before[2+c],clones[c].R,sizeof R);
#endif
    int ok=update(r, or_H, k, 1.0, OR_GATE > 0 ? OR_GATE : INFINITY);
#if OR_CACHED && CACHED_ON
    if(ok) {
      double d[3],a2=0,amax=0,an; or_mat_delta(before[0],R,d); an=sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);a2+=an*an;if(an>amax)amax=an;or_reset_block(TH,d);
      or_mat_delta(before[1],R0,d); an=sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);a2+=an*an;if(an>amax)amax=an;or_reset_block(TH0,d);
      for(int c=0;c<nb;c++){or_mat_delta(before[2+c],clones[c].R,d); an=sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);a2+=an*an;if(an>amax)amax=an;or_reset_block(CORE+6*c,d);}
      fprintf(stderr,"RESET_DIAG %.9g %.9g\\n",sqrt(a2),amax);
    }
#endif
    return ok;
}'''
    if old not in s: raise RuntimeError('or_upd patch anchor mismatch')
    s=s.replace(old,new)
    Path(dst).write_text(s)
h.patch_source=patched
if __name__=='__main__': h.main()
