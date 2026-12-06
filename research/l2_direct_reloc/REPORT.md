# L2 PixLoc-lite v0 (offline) -- NEGATIVE, v1/v2 not started
Benchmark: #4's 938 true-revisit queries / 1535 queries, 22 val90 Room flights, keyframes every 12 frames from r2_revisit .rvd (filter pose+cov, ~45 triangulated pts/kf), candidates + init from filter pose (median init 14 cm / 1.2 deg). Depth = normalized-convolution densified sparse points. LM coarse-to-fine alignment (3 levels). Encoder: 3x3 1->4, dw3x3, 1x1 (~270k MAC/frame at 64x48), trained on 120 train Room flights (GT-triangulated sparse depth), unrolled LM, reprojection loss.
Results (gate cover/cost/rms, best-cost candidate; precision = err<10cm,3deg over accepted; recall over 938):
- raw 80x60: loosest gate recall 36% / precision 57%; tightest 12% / 83% (accepted-true median 4.2 cm / 0.8 deg). Ungated median terr 14.2 -> 10.4 cm.
- learned 64x48x4 (Lnear): recall 28% / precision 42%; best 4% / 62%; median 7.6-11 cm. Worse than raw.
Conclusion: precision >98% not reachable; sparse-depth direct alignment is the bottleneck (cost minimum biased at 0.6 m/45deg pairs; holdout-pair success@5cm only ~4-5% both raw and learned). Learned encoder gave only small pixel-error gain on synthetic holdout pairs (3.55 vs 4.69 px) and did not transfer. L3 gate: FAIL. Code: common.py align.py train.py bench.py summ.py prep.py; results res/bench_*.json.

# v0b (one more debug iteration) -- still below stop criterion; STOP
Changes: (1) keyframe depth from all filter-triangulated world points seen within +-72 frames, projected into the kf (hundreds of pts vs 45), plus sparse mode (only pixels near a point, no densification); (2) crash fixed, GT-init (10-25cm/5-10deg) raw variant run; (3) robust log(1+r^2) cost already in LM, added cost-ratio (final/initial) + Hessian sigma to the gate; gates grid-searched on the benchmark itself (optimistic).
Recall of 938 / precision (10cm,3deg), accepted-true median err:
- raw acc-depth dense, filter init: 6.6% @ 95%, none @ 98% (2.2cm/0.5deg)
- raw acc-depth SPARSE, filter init (best): 14.6% @ 95.2% (2.5cm/0.5deg); 7.6% @ 98.6% (2.1cm/0.35deg). Ungated median 14.5 -> 10.1 cm.
- raw acc sparse, GT+10-25cm/5-10deg init: 6.6% @ 95.4%; 5.9% @ 98.2% (1.4cm/0.3deg). Ungated 17.1 -> 11.9 cm, 7.4 -> 2.3 deg.
- learned enc (Lnear, trained on old dense depth) acc sparse: none at >=95%.
Verdict: geometry fix more than doubled high-precision recall (6% -> 15%) with excellent accepted accuracy, but recall stays far below 25% @ 95% and 40-50% @ 98%. Stop L2 per coordinator rule. v1/v2 not run. (Retraining encoder on sparse accumulated depth was not done; the learned encoder gave no gain over raw in v0.)

# v1 replay test (open-loop approximation) -- Room gain -0.98 cm (3 rep), borderline; not ported to C
Method: v0b best raw sparse config (accumulated depth, sparse pixels, filter init) accepted relocs on 22 val90 Room flights (res/bench_v1_src.json, gentab.py) -> embedded per-frame table (flight, query frame q, keyframe j, estimated T_q<-j, sigma_t 5 cm, sigma_r 1.5 deg) -> cal40_or.c (r2 oracle harness on p1a_spikes/srcs/cal40_r0.c) + rl_block.c (switch RL, default 0). Update: kf pose stored in-filter every 12 frames with its position var and rotation var; measurement sigma = sigma_meas^2 + stored-kf var (+ lever^2 * rot var) (Schmidt-style, no cross-cov); strict 6-DOF Mahalanobis gate chi2<16.8 using the filter's current P; then update(). Caveat: relocs computed on the dump (g5) trajectory, not the cal40 trajectory, and gate thresholds tuned in-sample.
Checks: RL=0 + harness == cal40 val90 Room ATEs bit-exact (3 reps, max diff 0). Null (sigma 1e6): Room mean delta -0.3 mm, max per-flight 4.8 mm (not bit-identical: update() numerics).
Room ATE (22 flights, 3 reps r0/r1/r2 = PIXEL_STD 0.6/0.606/0.594), base 0.2875 (0.2726/0.2895/0.3005):
- 95% op (146 reloc updates, table precision 95.2%): 0.2777 (0.2606/0.2841/0.2885) = -0.98 cm (-1.2/-0.5/-1.2 per rep)
- 98% op (72 updates, precision 98.6%): 0.2824 = -0.51 cm
Only ~7 updates/flight vs. oracle (-5.3 cm with GT-quality dense revisits). Forest/Warehouse: table has no entries (benchmark is Room-only), so zero FP by construction, not independently tested. val90/val749 not run (Room gain <1 cm; wscore.py not found in repo). Overall val90 weighted effect would be ~ -0.3 cm (Rooms ~27% of flights). Step (2) C port not done.
