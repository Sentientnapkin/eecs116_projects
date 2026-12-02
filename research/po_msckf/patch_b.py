s=open('tav_po.c').read()
def rep(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
rep('    mh_state = (frac >= MHY_FRAC && prom >= MHY_PROM) ? 1 : 2;','    mh_state = (frac >= MHY_FRAC && prom >= MHY_PROM) ? 1 : 0;')
rep('        } else if (frame_no >= MHY_N0) mh_anchor();\n        return;',
'''        } else if (frame_no >= MHY_N0 && (frame_no & 7) == 0) { mh_anchor(); if (mh_state == 0 && frame_no > MHY_TMAX) mh_state = 2; }
        if (mh_state == 0 && frame_no > MHY_N0 && (frame_no & 1) == 0 && frame_no < MHY_TMAX) {
            mh_collect(img);
            for (int i = 0; i < mh_nn && mh_na < MHY_AMAX; i++) { double nw[3]; mh_world(mh_n[i], nw); for (int c = 0; c < 3; c++) mh_acc[mh_na][c] = (float)nw[c]; mh_na++; }
            if (mh_na > MHY_AMAX - 400) mh_na = 0;
        }
        return;''')
rep('#ifndef MHY_NMAX','#ifndef MHY_TMAX\n#define MHY_TMAX 400   /* give up looking for a Manhattan frame after this frame */\n#endif\n#ifndef MHY_YMAX\n#define MHY_YMAX 0.35  /* rad: reject a yaw update whose residual vs the prediction exceeds ~20 deg (no 90 deg swaps) */\n#endif\n#ifndef MHY_NMAX')
rep('    if (sqrt(vy) > MHY_MAXSY) { mh_nrej++; return; }','    if (sqrt(vy) > MHY_MAXSY || fabs(ry) > MHY_YMAX) { mh_nrej++; return; }')
open('tav_po.c','w').write(s)
