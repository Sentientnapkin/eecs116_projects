# F3 depth-free flow/epipolar constraints — v0 REPORT (verdict: KILL, no physical signal)

Setup: tav.c (g38d100 base flags) + p0b GT harness (tav_f3.c = mk_p0b output + f3_diag block, switch F3_DIAG default 0; build d0 sha dabf2520a8bc9f20, eval via run_eval.sh) on the Forest pool (39 flights, w13 + rest26, 7871 clone-pair samples).
At every clone, for the newest clone pair (a,b): epipolar rows n_i=(R_a b_a)x(R_b b_b), n.t=0 over all live tracks seen at both clones (robust IRLS, 3 sigma), translation direction = null vector, compared with GT camera displacement direction. Also separately for tracks the MSCKF drops (died with only 2 clone obs). Filter comparators: filter clone displacement direction + angular sigma from its covariance. Aggregation: agg0.py. Raw: res/d0.pool.f3d.

Direction error (deg, median) vs baseline (m):
| base | filter | epipolar all tracks (filter R) | epipolar (GT R) | filter sigma | epi sigma |
| .10-.20 | 8.7 | 14.0 | 4.7 | 4.8 | 5.5 |
| .20-.35 | 4.8 | 8.0 | 2.7 | 2.5 | 3.6 |
| .35-.60 | 2.8 | 4.8 | 2.0 | 1.4 | 2.4 |
| >.60 | 2.0 | 3.5 | 1.9 | 1.0 | 1.8 |
- Epipolar direction is worse than the filter at every baseline; with GT rotation it matches the filter -> its error is dominated by rotation (yaw/gyro) error, which depth-free constraints cannot fix (that is the infinity-point/P4 failure mode again).
- Information vs filter covariance (angular precision ratio, base>=0.2 m): all-track epipolar 0.38 median (and this information is already inside the MSCKF for tracks with >=3 obs); dropped n==2 tracks: 0.033 median (mean 0.16), i.e. ~3% extra precision. Dropped tracks exist in only 21% of clone cycles (median 2, >=4 in those cycles ~5 tracks); their epi direction error 6.9-7.2 deg vs filter 2.5-2.7 deg on the same cycles.
- Flow-rate/null-space form (flow = w x b + (I-bb^T)v/Z, Z eliminated over >=3 frames) is the same information as epipolar over 2-3 frames (no depth), so the same ceiling applies; not built.
Conclusion: no usable information in short-lived/low-parallax tracks beyond what the filter already has; v1/v2 not run (incubation rule: kill on no v0 signal).
