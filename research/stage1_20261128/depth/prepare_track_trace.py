from pathlib import Path
src=Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/strong/r4_strong_clone_oracle.c').read_text()
out=Path(__file__).resolve().parent/'builds'/'r4_depth_trace.c'; out.parent.mkdir(exist_ok=True)
# Diagnostics only: save clone id -> raw vision frame and log accepted MSCKF feature observations with native pixel coords.
src=src.replace('#ifndef EDGE\n#define EDGE 0', '#ifndef DEPTH_TRACE\n#define DEPTH_TRACE 0\n#endif\n#ifndef EDGE\n#define EDGE 0',1)
src=src.replace('static Clone clones[MAX_CLONES + 1];\n', 'static Clone clones[MAX_CLONES + 1];\n#if DEPTH_TRACE\nstatic int depth_clone_frame[4096];\n#endif\n',1)
needle='''    clones[nclones].id = clone_counter++;
#if OR
'''
repl='''    clones[nclones].id = clone_counter++;
#if DEPTH_TRACE
    depth_clone_frame[clones[nclones].id & 4095] = frame_no;
#endif
#if OR
'''
assert needle in src; src=src.replace(needle,repl,1)
needle='''    if (!triangulate(&o, ci, pf)) { tc_tri++; return 0; }
#if FC_RMAX_ON
'''
repl='''    if (!triangulate(&o, ci, pf)) { tc_tri++; return 0; }
#if DEPTH_TRACE
    for (int k = 0; k < o.n; k++) {
        double Rwc_[9], pwc_[3], d_[3], pc_[3];
        camera_pose(&clones[ci[k]], Rwc_, pwc_);
        for (int j = 0; j < 3; j++) d_[j] = pf[j] - pwc_[j];
        m3tvec(Rwc_, d_, pc_);
        fprintf(stderr, "DTR %d %d %d %d %.9f %.9f %.9f\\n", depth_clone_frame[o.cid[k] & 4095], frame_no, o_in->tid, k, fx * o.x[k] + cx, fy * o.y[k] + cy, pc_[2]);
    }
#endif
#if FC_RMAX_ON
'''
assert needle in src; src=src.replace(needle,repl,1)
# New estimate starts from clean frame mapping for repeatable per-episode traces.
needle='''        frame_no = 0; clone_every = CLONE_EVERY; min_obs = MIN_OBS; tri_min_eig = TRI_MIN_EIG;
'''
repl='''        frame_no = 0; clone_every = CLONE_EVERY; min_obs = MIN_OBS; tri_min_eig = TRI_MIN_EIG;
#if DEPTH_TRACE
        memset(depth_clone_frame, 0xff, sizeof depth_clone_frame);
#endif
'''
assert needle in src; src=src.replace(needle,repl,1)
out.write_text(src)
print(out)
