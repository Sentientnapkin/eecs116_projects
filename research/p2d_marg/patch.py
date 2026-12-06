import re
s=open('base.c').read()
# 1. config + remove_clone_at + state, placed before clone_index
a='static int clone_index(int id) {'
new='''#ifndef P2D
#define P2D 0          /* p2d_marg: 0 off (pure FIFO); 1 marginalise the 2nd-newest clone when the newest pair has low parallax; 2 also on track collapse */
#endif
#ifndef P2D_DISP
#define P2D_DISP 3.0   /* px: median de-rotated disparity between the two newest clones below which the older of them is redundant */
#endif
#ifndef P2D_NT
#define P2D_NT 25      /* mode 2: fewer than this many tracks shared by the two newest clones */
#endif
#ifndef P2D_MINC
#define P2D_MINC 6     /* never shrink the window below this many clones */
#endif
static double p2d_med = 1e9; static int p2d_n;
static long p2d_cnt;
static void remove_clone_at(int idx) {
    int newD = D - 6, off = CORE + 6 * idx;
    for (int i = 0; i < newD; i++) {
        int si = i < off ? i : i + 6;
        for (int j = 0; j < newD; j++) {
            int sj = j < off ? j : j + 6;
            Pm[i * MAXD + j] = Pm[si * MAXD + sj];
        }
    }
    D = newD;
    memmove(clones + idx, clones + idx + 1, (nclones - idx - 1) * sizeof(Clone));
    nclones--;
}

'''
assert a in s; s=s.replace(a,new+a,1)
# 2. export disparity stats from vision_zupt
a='''    if (n < ZUPT_MIN_FEATURES) return;
    for (int i = 1; i < n; i++) { /* insertion sort'''
assert a in s
s=s.replace(a,'''    p2d_n = n; p2d_med = 1e9;
    if (n < ZUPT_MIN_FEATURES) return;
    for (int i = 1; i < n; i++) { /* insertion sort''',1)
a='    gate_last = median;\n'
assert s.count(a)==1
s=s.replace(a,a+'    p2d_med = median;\n',1)
# 3. hook in the AN_ACE clone block
a='''            vision_zupt(); cloned = 1;
            gov_used += GC_CLONE;
        }
    }
    /* MSCKF features within the budget'''
assert s.count(a)==1
h='''            p2d_n = 0; p2d_med = 1e9;
            vision_zupt(); cloned = 1;
            gov_used += GC_CLONE;
#if P2D
            if (nclones > P2D_MINC && nclones >= 3 && (p2d_med < P2D_DISP || (P2D >= 2 && p2d_n < P2D_NT))) {
                int vid = clones[nclones - 2].id;
                remove_clone_at(nclones - 2); p2d_cnt++;
                for (int i = 0; i < MAX_TRACKS; i++) {
                    Obs *o = &tracks[i].obs; int k = 0;
                    for (int j = 0; j < o->n; j++)
                        if (o->cid[j] != vid) { o->cid[k] = o->cid[j]; o->x[k] = o->x[j]; o->y[k] = o->y[j]; k++; }
                    o->n = k;
                }
#if EDGE
                edge_drop_clone(vid);
#endif
            }
#endif
        }
    }
    /* MSCKF features within the budget'''
s=s.replace(a,h,1)
open('p2d.c','w').write(s)
