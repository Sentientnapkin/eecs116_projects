# F1 v0 (instrumentation + d1000-vs-d100 window analysis)
Base g38d100 flags (tav.c, GOV_B 3.8e6, P1A_CAL=1 VVP_DEFER=0 TA_MODE=0). "d1000" = same build with DETECT_MIN_SCORE default 1000 (= vd0gb38).
Instrumentation: srcs/f1d.c (mk_dump.py patch of server_twin/srcs/tav.c, switch F1_DUMP default 0) prints per frame to stderr:
live before/after KLT and after detect, cells with best corner >=1000/>=300/>=100, intensity q5/q50/q95, mean |grad|, tracked line samples,
empty cells / empty cells with strong / only weak corner, est. fuel. Dump build ATE is bit-identical to g38d100_r0 (GOV uses estimated fuel).
Data: val749 minus twin_72/twin_24/twin_120/v2_72 members minus val90 (a1_tab.py), both builds PIXEL_STD 0.6, 2 s windows (40 frames, startup 3 s skipped), 16940 windows / ~420 flights.
Target: window drift growth |e(t1)-e(t0)| (e = est - GT in the unaligned frame). Output: tab_v0.npz, v0_summary.txt.
## Findings
- Full val749 (n=749): d1000 0.461 (R .326 W .467 F .656) vs d100 0.427 (R .271 W .448 F .633). Forest does NOT regress locally (server +7.7 cm does not reproduce on val749).
- Mean window drift growth (m) d1000 -> d100: Room 0.153->0.133, Warehouse 0.157->0.153, Forest 0.221->0.221. B<A in 59% / 51% / 51% of windows.
- Benefit is concentrated in Rooms with few live tracks: window gain by live-track quartile (<=14, <=27, <=46, >46): -3.8, -1.9, -1.5, -0.7 cm; same trend for cov1000, contrast (q95-q5), gradient energy, lines (all low texture -> weak corners help). Warehouse/Forest: no monotone signal (|rho|<0.02). Forest live ~ 60 (grid full, cov1000 ~58/60), so the threshold rarely binds there.
- Per-window predictability is essentially nil: ridge on 11 stats, flight-grouped 5-fold CV R2 = 0.008 (corr 0.09). A gate "use d100 iff predicted benefit" gets 0.1629 vs always-d100 0.1621 vs d1000 0.1718; the oracle min() 0.129 is mostly paired-run noise.
=> A fitted per-frame controller from image stats has nothing to learn beyond the coarse 'sparse texture -> admit weak corners' rule. v1 therefore uses a <=3-parameter zero-fuel rule (weak corner admitted only in grid holes), not a fitted MLP.
