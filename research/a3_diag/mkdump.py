import sys
s=open('/data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj/srcs/vA.c').read()
a='    vt_prep(); vt_forward();\n}'
assert s.count(a)==1
d='''    vt_prep();
#if VTDUMP
    { fprintf(stderr, "VTD %d %d %d\\n", vt_n, ia, ib);
      fprintf(stderr, "VTV"); for (int i = 0; i < 19; i++) fprintf(stderr, " %.9g", vt_vec[i]); fprintf(stderr, "\\n");
      fprintf(stderr, "VTI"); for (int i = 0; i < 42; i++) fprintf(stderr, " %.9g", vt_imu[i]); fprintf(stderr, "\\n");
      fprintf(stderr, "VTG"); for (int i = 0; i < 7 * 3072; i++) fprintf(stderr, " %.6g", vt_img[i]); fprintf(stderr, "\\n"); }
#endif
    vt_forward();
#if VTDUMP
    fprintf(stderr, "VTO"); for (int i = 0; i < 6; i++) fprintf(stderr, " %.9g", vt_out[i]); fprintf(stderr, "\\n");
#endif
}'''
s=s.replace(a,d); open('/data/backups/rganapa/Sebastian/eecs116_projects/research/a3_diag/dump.c','w').write(s)
