# F4 report (v0 + v1 of (a); v0 of (b)); base g38d100 (rebuild sha 706dac8a verified; SUPER=0 build is bit-identical)

## (a) SUPER-style per-track information weighting
v0 (instrumented build tav_log.c, SF_LOG=1, val90 82 flights, 139k accepted tracks; ATE 0.452 same as base):
- Target = GT-pose triangulation reprojection RMS (true measurement-noise proxy, gtres.py; frame offset 0 verified) vs filter-pose RMS.
- Existing assumed sigma = max(0.6, own residual) (fc_hw). True median 0.33 px (Forest 0.39, Room 0.39, Warehouse 0.25): global over-estimate, scene dependent.
- log(gt/assumed) R2 (flight-split holdout): own residual 0.49; + parallax/depth/conditioning(lmin/lmax) -> 0.496 (+0.007). Jacobian norm, n obs, depth ratio: ~0.
  NIS reaches 0.63 but is pose-error contaminated (closed list: NIS/Huber), not used.
- Extra signs: sigma grows with parallax (-0.147 std) and conditioning (+0.209) = long/well-baselined tracks carry more KLT drift (same physics as TA_MODE age noise), consistent across classes.
- Conclusion: beyond the filter's own residual weighting, the cheap stats explain <1% of noise variance.
v1 closed loop (SUPER switch, default 0; r0 only, 1 rep): val90 base 0.452 / A=1 0.453 / A=0.5 0.454 / A=-1 (negative control) 0.458.
Forest pool (39): base 0.774 / A=1 0.746 / A=0.5 0.720 / A=-1 0.755. Per-flight delta sd 0.2-0.3 m, so the Forest "gains" (-0.03..-0.05) are within noise, and the sign-flipped control improves too. Tails: no blowup (max 2.62 -> 1.84/1.86/2.03; top5 1.73 -> 1.28/1.48/1.55; worst single-flight regression +0.38..+0.64, base-vs-variant chaotic).
Verdict: no physical signal -> stop (not escalated to v2/twin_72/val749). Not recommended.

## (b) fixed-lag keyframe GN smoother oracle (smoother.py; scipy via PYTHONPATH tmp/f4pkgs)
8 KFs at the filter's clone frames (6 apart), landmarks as variables (Huber), IMU preintegration with first-order bias Jacobians, Schur marginalization prior, GT gravity direction, filter's accepted tracks (TRK dump) and filter poses as init. 30 val90 Forest flights.
EKF (KF-frame ATE) 0.669, rot 1.59 deg mean / 2.28 deg end; smoother newest 1.50 (rot 3.78/7.41), oldest/lagged 1.45; with velocity priors from EKF (0.15/0.4 m/s) 1.94/1.81. Smoother better on 2/30 flights.
Verdict: far below the 10% gain gate (about 2x worse). Caveat: the oracle lacks the filter's A2 velocity net / line / startup information, which the EKF uses, and my window only equals the filter's own 8-clone window, so relinearization alone is not shown to help. No C version.

Files: mk_log.py/tav_log.c, mk_sup.py/tav_f4.c (SUPER switch), gtres.py, fit0.py, smoother.py, ev.sh, res/*.json, builds/.
