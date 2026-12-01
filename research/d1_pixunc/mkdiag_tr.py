"""mkdiag_tr.py IN OUT : add TR lines (stderr, DIAG>=2): per-observation reprojection residual of each point feature after the filter's own triangulation."""
import sys
s=open(sys.argv[1]).read()
old="    if (!triangulate(&o, ci, pf)) { tc_tri++; return 0; }\n#if FC_RMAX_ON"
assert s.count(old)==1
new="""    if (!triangulate(&o, ci, pf)) { tc_tri++; return 0; }
#if DIAG >= 2
    if (!g_dx) {
        fprintf(stderr, "TR %d %d", frame_no, o.n);
        for (int k = 0; k < o.n; k++) {
            double Rwc[9], pwc[3], dpt[3], pc[3];
            camera_pose(&clones[ci[k]], Rwc, pwc);
            for (int i = 0; i < 3; i++) dpt[i] = pf[i] - pwc[i];
            m3tvec(Rwc, dpt, pc);
            fprintf(stderr, " %d %.6f %.6f %.4f %.4f", o.cid[k], o.x[k], o.y[k], (o.x[k] - pc[0] / pc[2]) * fx, (o.y[k] - pc[1] / pc[2]) * fx);
        }
        fprintf(stderr, "\\n");
    }
#endif
#if FC_RMAX_ON"""
open(sys.argv[2],'w').write(s.replace(old,new))
