from pathlib import Path
p=Path(__file__).resolve().parent/'src/solution.c'
s=p.read_text()
header='''
static int ds_frame;
static double ds_t[1200], ds_v[1200][3], ds_p[1200][3], ds_R[1200][9], ds_initial_R0[9], ds_pre[3];
static void ds_init(double t) { ds_frame=0; memcpy(ds_initial_R0,R0,sizeof R0); ds_t[0]=t; memcpy(ds_v[0],vel,sizeof vel); memcpy(ds_p[0],pos,sizeof pos); memcpy(ds_R[0],R,sizeof R); }
static void ds_before(void) { memcpy(ds_pre,pos,sizeof pos); }
static void ds_after(double t) {
 int f=++ds_frame; if(f>=1200) return; ds_t[f]=t; memcpy(ds_v[f],vel,sizeof vel); memcpy(ds_p[f],pos,sizeof pos); memcpy(ds_R[f],R,sizeof R);
 if(f%5) return;
 int c=-1, count=0; for(int i=0;i<nclones;i++) if(fabs(clones[i].dt_time-ds_t[f-5])<1e-8) {c=i;count++;}

 double a[3],b[3],cv[3], rr[9], ra[9];
 for(int i=0;i<3;i++) {a[i]=pos[i]-ds_p[f-5][i]; b[i]=ds_pre[i]-ds_p[f-5][i]; cv[i]=ds_v[f-5][i]*(t-ds_t[f-5]);}
 double ap[3],bp[3],cp[3]; m3tvec(ds_R[f-5],a,ap);m3tvec(ds_R[f-5],b,bp);m3tvec(ds_R[f-5],cv,cp);
 m3tmul(ds_initial_R0,ds_R[f-5],rr);m3tmul(R_bc,rr,ra);
 fprintf(stderr,"DS_ROW %d %.17g %.17g",f,ds_t[f-5],t);
 for(int i=0;i<3;i++) fprintf(stderr," %.17g",ap[i]);
 for(int i=0;i<3;i++) fprintf(stderr," %.17g",bp[i]);
 for(int i=0;i<3;i++) fprintf(stderr," %.17g",cp[i]);
 for(int i=0;i<9;i++) fprintf(stderr," %.17g",ra[i]);
 for(int i=0;i<3;i++) fprintf(stderr," %.17g",vel[i]);
 for(int i=0;i<3;i++) fprintf(stderr," %.17g",bg[i]);
 for(int i=0;i<3;i++) fprintf(stderr," %.17g",ba[i]);
 fprintf(stderr," %d %d %d\\n",nclones,tc_rows,count);
}
'''
needle='/* config: {"width",'
assert needle in s;s=s.replace(needle,header+'\n'+needle,1)
s=s.replace('        write_state(out);','        ds_init(t);\n        write_state(out);',1)
s=s.replace('    dt_apply(t);\n    vision(frame);','    dt_apply(t);\n    ds_before();\n    vision(frame);\n    ds_after(t);',1)
p.write_text(s)
