"""mk_inc.py: cal40_r0.c + slam_block.c -> src/inc.c (all behind INC_SLAM, default 0)"""
blk=open('slam_block.c').read()
pre='''/* ---- INC_SLAM prelude ---- */
#ifndef INC_SLAM
#define INC_SLAM 0
#endif
#if INC_SLAM
#define SLC(s) (SLB + 3 * (s))
typedef struct { int on, tr, age, fail, nup, birth, lost, lostf; double lastm2; } SlmInfo;
static SlmInfo slm[SL_N];
static double lm[SL_N][3];
static int lm_on[SL_N];
static int slam_flag[MAX_TRACKS], slam_cool[MAX_TRACKS];
static void slam_reset(void) { memset(lm, 0, sizeof lm); memset(lm_on, 0, sizeof lm_on); memset(slm, 0, sizeof slm); memset(slam_flag, 0, sizeof slam_flag); memset(slam_cool, 0, sizeof slam_cool); }
#define SLAM_RESET() slam_reset()
#ifndef SL_EXCL
#define SL_EXCL 1   /* 1: tracks bound to a landmark are excluded from the MSCKF */
#endif
#define SLAM_TR(i) (slam_flag[i] && SL_EXCL)
#else
#define SLAM_RESET() ((void)0)
#define SLAM_TR(i) 0
#endif
'''
blk=blk.replace('#define SLC(s) (SLB + 3 * (s))\ntypedef struct { int on, tr, age, fail, nup, birth, lost, lostf; double lastm2; } SlmInfo;\nstatic SlmInfo slm[SL_N];\nstatic int slam_flag[MAX_TRACKS], slam_cool[MAX_TRACKS];\n','')
i=blk.index('static void slam_reset(void) {'); j=blk.index('static void slam_drop')
blk=blk[:i]+blk[j:]
blk=blk.replace('        for (int k = 0; k < o.n; k++) ; /* (clone indices unchanged) */\n','')
blk=blk.replace('#define SLAM_RESET() slam_reset()\n#else\n#define SLAM_RESET() ((void)0)\n#endif','#define SLAM_STEP() slam_step()\n#define SLAM_MANAGE() slam_manage()\n#else\n#define SLAM_STEP() ((void)0)\n#define SLAM_MANAGE() ((void)0)\n#endif')
s=open('../p1a_spikes/srcs/cal40_r0.c').read()
def rep(old,new,count=1):
    global s
    n=s.count(old)
    assert (n==count) if count else n>0,(old[:60],n)
    s=s.replace(old,new)
rep('#define MAXD (CORE + 6 * (MAX_CLONES + 1))','''#ifndef INC_SLAM
#define INC_SLAM 0
#endif
#ifndef SL_N
#define SL_N 12   /* landmark slots (even: D stays a multiple of 6) */
#endif
#if INC_SLAM
#if VKC
#define SLB 24
#else
#define SLB 18
#endif
#undef CORE
#define CORE (SLB + 3 * SL_N)
#endif
#define MAXD (CORE + 6 * (MAX_CLONES + 1))''')
rep('static int nclones, clone_counter, frames_since_clone;\n','static int nclones, clone_counter, frames_since_clone;\n'+pre)
rep('    if (VKC) for (int i = 0; i < 3; i++) vk_nom[i] += dx[VK + i];\n','    if (VKC) for (int i = 0; i < 3; i++) vk_nom[i] += dx[VK + i];\n#if INC_SLAM\n    for (int s = 0; s < SL_N; s++) if (lm_on[s]) for (int i = 0; i < 3; i++) lm[s][i] += dx[SLB + 3 * s + i];\n#endif\n')
rep('#define MAX_ROWS (MAX_BATCH * (2 * MAX_OBS - 3))\n',blk+'\n#define MAX_ROWS (MAX_BATCH * (2 * MAX_OBS - 3))\n')
rep('if (t->obs.n >= min_obs && nlost < 2 * MAX_TRACKS)','if (t->obs.n >= min_obs && !SLAM_TR(i) && nlost < 2 * MAX_TRACKS)',0)
rep('memset(Pm, 0, sizeof Pm);','memset(Pm, 0, sizeof Pm); SLAM_RESET();',0)
rep('if (tracks[i].alive && o->n >= min_obs && o->cid[0] == oldest) gov_take_track(i, &rw, cap, &nb);','if (tracks[i].alive && !SLAM_TR(i) && o->n >= min_obs && o->cid[0] == oldest) gov_take_track(i, &rw, cap, &nb);',0)
rep('    /* MSCKF features within the budget (none while the startup net is pending: NS_HOLD) */\n    int cap = GOV_FREE_ROW','    SLAM_STEP();\n    /* MSCKF features within the budget (none while the startup net is pending: NS_HOLD) */\n    int cap = GOV_FREE_ROW')
rep('    tc_rows = rw; gov_nb = nb;\n#if VSPLIT','    if (cloned) SLAM_MANAGE();\n    tc_rows = rw; gov_nb = nb;\n#if VSPLIT')
open('src/inc.c','w').write(s)
