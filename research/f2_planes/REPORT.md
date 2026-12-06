# F2 planes (Rooms, g38d100 base; base sha 706dac8a verified)

## (a) Relocalization re-audit (#4 P3P) on g38d100 -- NEGATIVE, L2 replay not run
RVD dump harness ported onto tav.c (tav_rvd.c, OR=1 RVD=1), 22 val90 Room flights, reloc_offline.py unchanged logic (FAST+BRIEF, AP3P RANSAC).
- triangulated pts per keyframe: 34.5 mean / 36 median (2132 kfs; old g5 dump ~45): NO density jump.
- true-revisit queries 1137 (old 938). Best P3P inliers per query: p50 0, p90 6, max 10 (old p50 0, p90 5, max 10); matches p50 9.
- accepted at >=8 inliers: 21 queries, recall 2% (old 1%), precision 100% (terr med 9.8 cm). >=12 inliers: 0.
- Recall at >=95% precision ~2% << 30% gate => L2 replay harness not run (prior v0b best 14.6% @95% w/ accumulated depth, 1-cm gain, unchanged).

## (b) Point-on-plane MSCKF constraints
v0 (plane_v0.py, causal online RANSAC on filter points, vertical walls + floor, vs GT-triangulated reference, 17.4k pts, 22 rooms): 14-47% of points assigned
(band 3-12 cm); projecting onto plane does NOT reduce error (depth err 4.3->4.5 cm, 3D med 5.0->5.8 cm; every threshold). Caveat: reference shares pixel noise.
v1 closed loop (tav_pl.c, switch PL default 0; PL=0 bit-exact sha 706dac8a; staggered 8-hyp/frame RANSAC, 256-pt ring, <=6 planes, wall-confidence gate so Forest ground is never used alone;
extra row n.pf=d, Hx=0, Hf=n, sigma 0.08 + 2 mm/frame age growth, stochastic-constraint/Schmidt style). val90 Room 22 flights, 3 reps (pool r2_revisit/pool_room), mean ATE m:
base 0.2397 | null (sigma 1e6) 0.2403 (+0.6 mm, null OK) | sig .08/asg .06 0.2390 | sig .03 0.2397 | sig .02 0.2413 | sig .15/asg .10 0.2377 (-2.0 mm, within rep noise ~2 mm).
Verdict: no physical signal (v0) and no ATE signal (v1) after one tuning pass -> KILL per incubation rule; v2 (fuel, twin_72, val749) and Forest check not run.
Reason: plane residuals (~4-5 cm) are as large as the constraint sigma needed to be safe; planes are fit from the same drifted points, so the row adds little new information about pose.
Files: tav_pl.c, pl_block.c, plane_v0.py, res/plane_v0_*.json, logs/ev_*_pool_room.log, builds/pl*_r{0,1,2}.
