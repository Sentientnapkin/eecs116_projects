# r5-deadskip: (1) dead-skip idea is moot; (2) bit-exact KLT template reuse on r4-vscexact

Starting point: `exp/r4-vscexact` (uploaded 2cd71bc70722fe63: server 0.391 m @ 2,768,446, area 4.186). Copied here:
`r4.c`, `mk.sh`, `bld.sh`, `tools/`, `src/`, `r4-vscexact.wasm` (paths rewritten to this folder, workspace `~/ws_r5dead`).
No training and no data sets are involved, so there is nothing to leak-check. twin120 was used only for bitwise
parity (no tuning).

## 1. The dead-skip idea (move `if (sk && !gflag[g_cur_b]) return 0;` up): killed, there is no pass 1
`r4.c` line 8 fixes `#define ITER_UPD 1` before every `#ifndef ITER_UPD` default (snace6e1's flags block). The iterated
`msckf_update` (`#if ITER_UPD > 1`), the only code that writes `g_dx`, is therefore not compiled. `g_dx` stays NULL,
`sk = GATE2 && g_dx` is always 0, and line_rows / feature_rows run once per batch with nothing discarded.
```bash
wsl.exe bash $H/tools/ppcheck.sh $H/r4.c   # clang -dM -E with bld.sh's flags
# -> ITER_UPD 1, ITER_TH 0.1, GATE2 1, IT2_GOV 0; writers of g_dx in preprocessed source: 0; save_state/restore_state: 0
```
So the pass-1 skip has nothing to cut (0 of the peak frames take pass 1).

## 2. Coordinator's stretch goal: KLT template precompute (+ a free variant found on the way)
Kill test (r4 PROF build `../r4-vscexact/prof/p_r4.wasm` on the 10 heldout_s3 flights with the highest r4 peak,
`tools/prof10.sh`, analysed with `tools/clonepk.py`; r4 non-PROF per-frame fuel from `tools/slack.py` on
`~/data/agents/parity52_r4`): the r4 peak frame is a clone frame on 8 of the 10 flights, and its predecessor has
285k-1.6M of slack on all 10 (passes). But 2 of the 10 peaks are non-clone frames (9010469 f515, 9300867 f39), and on
9300741 the peak clone frame has no KLT. KLT on the peak clone frames: 68-285k.

The change (`tools/patch_kc.py r4.c r5.c`, switches `R5_KC`, `R5_PRE`, both default 1):
- `klt_tmpl`: the template block of `klt_i` (10x10 bilinear samples of the previous image, gradients, Hessian, det,
  min eigenvalue per level), moved unchanged into an inline function. It is a pure function of (image, x0, y0).
- **R5_KC** (pure dedup, every frame): the forward-backward check at frame t calls `klt(cur = I_t, prev, nx, ny, ...)`,
  whose template is I_t at the track's new position. The track keeps `t->x = nx`, so frame t+1's forward
  `klt(prev = I_t, ..., t->x, t->y)` builds the same template. The backward call stores it in a per-slot cache; the forward
  call reuses it when the key (image buffer, that buffer's pyramid generation `kc_gen`, bit patterns of x0 and y0) matches.
  `build_pyramid` bumps `kc_gen[which]`. FB_PERIOD = 2, so half the forward templates are free on every frame.
- **R5_PRE** (shift): at the end of `vision()`, when the next frame is predicted to be a clone frame (same ACE expressions,
  no side effects), `klt_pre` builds the still-missing forward templates of all live tracks.
- The key check makes it exact whatever the prediction or track edits do (a miss recomputes). No fast-math, so the
  stored doubles are those the original code computes. `gov_klt_cnt` still counts only klt_i calls.

## Commands (source to wasm)
WSL with `~/.venv` (viobench). `H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip`.
```bash
bash $H/mk.sh $H/r5-deadskip.wasm               # sources -> r2 patches -> patch_vsc -> patch_vvp (cmp = r4.c) -> patch_kc -> r5.c -> wasm
bash $H/mk.sh $H/r5kc.wasm "-DR5_PRE=0"         # stage: R5_KC only
#   (tools/build2.sh does both + viobench check, run as: wsl.exe bash agents/heavy.sh bash $H/tools/build2.sh)
viobench check $H/r5-deadskip.wasm              # check: ok
# parity + fuel vs r4-vscexact.wasm (per-frame float64 pose+twist as uint64, and per-frame fuel)
bash $H/tools/lists.sh                          # heldout52.list, twin120.list (120), hard.list (19)
bash $H/tools/run_h52.sh                        # r4 / r5 / r5kc on heldout_s3 -> par_h52.txt
bash $H/tools/run_rest.sh                       # r4 / r5 on twin120 + hard -> par_rest.txt
python3 $H/tools/vana5.py ~/data/agents/r5v_h52 ~/data/agents/r5v_tw ~/data/agents/r5v_hard
python $H/../../area_gain.py <2768446*ratio> 0.3908
```

## Results
Bitwise parity vs r4-vscexact.wasm (all 13 state doubles per frame as uint64, `tools/vana5.py`). Peak = max per-frame fuel.

| wasm | sha256 | heldout_s3 (52) | twin120 (120) | hard (19) | heldout agg. peak ratio | per-flight ratio median / worst (191) |
|---|---|---|---|---|---|---|
| `r5kc.wasm` (R5_KC only) | 584c2639f70d7dd0... | 52/52 identical | 120/120 | 19/19 | 0.9939 (2.825 -> 2.808M) | 0.9932 / 1.0000 |
| `r5-deadskip.wasm` (KC + PRE) | 5e0e84a27456f73d... | 52/52 | 120/120 | 19/19 | 0.9799 (2.825 -> 2.769M) | 0.9899 / 1.0212 |

- twin120 aggregate peak: 2,826,224 -> 2,826,233 (KC) / 2,826,346 (KC+PRE), ratio 1.000: its top flight's peak frame
  (s3v3tr-ro-9301603) gains nothing. hard aggregate: 0.9942 (KC) / 0.9888 (KC+PRE).
- PRE's cost lands on the frame before a clone frame (about +35-120k). Where that frame is the flight's peak, PRE makes it
  worse: s3va-fo-9010469 2.651 -> 2.707M (f515), s3v3tr-fo-9309803 +1.9%, ProcTHOR-133 +1.9%. KC alone is never worse
  than +10 fuel on any of the 191 flights.
- A gate for PRE was simulated (`tools/simgate.py`, `simgate2.py`) and not built. Gates on nb or rows never fire
  (pre-clone frames always run pre-take updates). gov_used saturates near GOV_B. A linear proxy of the guest counters
  only reaches r = 0.76.
- `r5off.wasm` (both switches 0, only the klt_tmpl refactor): fuel identical to r4 on every frame of the 10 top flights.
- Bug found on the way: R5_* first defaulted after build_pyramid, so `kc_gen++` compiled out and the cache never hit
  (fuel +1.2%, still exact). Fixed by defining the switches next to `pyr[]`. `dbg/mkdbg.py` + `tools/dbg.sh` is the
  hit/miss counter build (s3v3te-ro-9300636, 400 frames: 12,876 hits / 8,899 misses / 10,761 stores).
- Clean rebuild (`tools/clean.sh`, fresh `~/ws_r5dead_clean`) reproduces both sha256s.
- Price (`area_gain.py X 0.3908`, r4 = 4.186): x0.9939 -> 4.189, x0.9932 -> 4.190, x0.9899 -> 4.192, x0.9799 -> 4.198.

Outputs: `par_h52.txt`, `par_rest.txt`; per-frame data in WSL `~/data/agents/r5v_{h52,tw,hard,q10}`, PROF `r5p_prof`.
