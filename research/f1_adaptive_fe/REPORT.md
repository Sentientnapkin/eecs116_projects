# F1 adaptive front-end (v0, v1, v2) - NEGATIVE: nothing beats g38d100 on twin_72
See REPORT_v0.md for instrumentation/window analysis (srcs/f1d.c, tab_v0.npz, v0_summary.txt).
## v0 key result
Per-window predictability of "d100 helps vs hurts" from live/survival/coverage/contrast/gradient/lines stats is ~0 (flight-grouped CV R2 0.008). Only a coarse trend: Rooms with sparse texture (few live tracks, low contrast) gain most from weak corners (-3.8 cm per 2 s window at live<=14 vs -0.7 at live>46). Forest: grid full (live~60), no signal; d100 not worse than d1000 on val749 Forest (0.633 vs 0.656). Image stats cleanly separate scene class: strong-corner fraction of empty cells = 0.35-0.6 Room/Warehouse vs 0.87-0.96 Forest.
## v1 (srcs/f1c.c, switch F1_CTL default 0, zero extra scoring work; run_v1.sh, bld.sh, cfg1.txt)
Weak-corner (>=100) admission only in grid holes: <=NB of 8 neighbour cells occupied (or live<L). Null tests pass: NB=-1 == vd0gb38 ATEs, NB=8 == g38d100 bit-identical.
twin_72 3 reps (twin_score3: raw mean / cal / R W F / tail5 / peakL / gain):
g38d100 .292/.332/.181 .324 .480/.496/5.54/2.395 | vd0gb38 .300/.343 .194 .314 .497 /.538/5.39/2.272 | nb1 .304 | nb2 .302 | nb3 .303 | nb4 .299/.339 gain 2.303 | nb5 .297/.338 .188 .334 .479 gain 2.316 | nb3l35 .298 gain 2.292. All between d1000 and d100, none better than g38d100.
## v2 (scene gate F1_SF: EMA of strong/(strong+weak) cells; weak corners dropped while EMA > S)
S=.65 twin .295/.336 (R .185 W .319 F .488, gain 2.346, peak 5.54); S=.75 .298 (F .516); S=.85 .305; S=.75 slow EMA .304. Gate fires ~100% of Forest frames, ~0% Room/Warehouse, yet twin Forest does not improve (noise +-3-5 cm per Forest episode; the server Forest harm of d100 is not reproducible locally), so the gate only costs Room/Warehouse where it misfires.
No val90/val749 3-rep run done (twin_72 gate failed; incubation limit of 3 iterations reached). Candidate only for reference: f1sf65_r0 builds/f1sf65_r0/solution.wasm (not viobench-checked, not recommended).
## Takeaway
The d100 gain is not localizable by image statistics at window or frame scale; it is a diffuse benefit of more tracks in low-texture rooms. A fitted controller has no signal to fit. Forest cleanliness needs a server-side signal we cannot see locally (twin cannot reproduce 1411 +0.40 m).
