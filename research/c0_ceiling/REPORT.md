# C0: open-source VI/visual SLAM ceiling on our data (Room 22 val90, Forest w13 + rest26)

Scoring: VIOBench per-flight position RMSE (unaligned). Estimate = pose relative to first valid estimated pose, per-frame, identity before init, hold-last after loss (variant A, "VIOBench-style"); variant B anchors the first valid pose at GT (isolates tracking drift from init); HEADLINE = B over frames from first valid onward. No Sim3/SE3 alignment except the Sim3 diagnostic rows. No-init flights count as 10 m in tables; "fail" = >3 m. Full tables: tables.md. Per-flight scores: out/<system>/scores.json. Reference g38d100 = mean of 3 reps on same flights (gen3/evals st_g38d100_r{0,1,2}__val749.json): Room 0.239, w13 1.088, rest26 0.620 m.

## Sanity checks (conversion is correct)
Gyro integrated over each frame interval and mapped through T_body_camera matches GT camera rotation to 0.29 deg/frame (Room, true rotation 4.07 deg/frame; the inverse extrinsic gives 5.6 deg). Gravity recovered from accel+GT = 9.85 / 9.78 m/s^2. IMU-vs-GT angular-rate lag <=5 ms. DPVO (images+intrinsics only) gets Sim3 ATE 0.13 m median on Room. So extrinsics, timestamps, units, images are right; the ORB-SLAM3 VI failures are genuine (mid-flight start at speed, 100 deg FOV, texture-poor Forest, fast IMU-init scale).

## Systems
- ORB-SLAM3 mono-inertial (built from source, pangolin stubbed, loop closure ON / OFF via patched LoopClosing; 1500 feat default, plus 3000 feat/FAST 12-4 variant on Room+w13). Causal = pose returned by TrackMonocular at frame t, valid only after IMU init; final = all-frame trajectory of the largest map after Shutdown. Mapper drained between frames (unconstrained compute).
- DPVO / DPV-SLAM (proximity+retrieval loop closure, DISK/DPRetrieval) visual only, mono, scale arbitrary -> only Sim3 numbers meaningful. Causal = latest keyframe pose at frame t. rest26 DPV-SLAM only 2/26 (stopped for CPU cap).
- DBA-Fusion: built (GTSAM fork, sm_90 CUDA) and run on a Room flight; mid-flight VI init diverges (positions -115 m after 9 s, 30 min/flight) -> dropped, no pool numbers. Basalt: needs Pangolin, rosbag, opengv, fmt, CLI11, magic_enum... (>1.5 h) -> dropped.

## Results (mean / median ATE m; fail = >3 m or no init)
| system | Room | w13 | rest26 |
|---|---|---|---|
| g38d100 (ours, causal) | 0.24 / 0.21 | 1.09 / 0.99 | 0.62 / 0.51 |
| ORB3 VI loop ON, causal, GT-anchored from init | 5.14 / 4.08 (16 fail) | 16.9 / 12.4 (12) | 31.3 / 10 (23) |
| ORB3 VI loop OFF, causal, same | 6.66 / 5.25 (14) | 9.19 / 10 (10) | 10.6 / 10 (24) |
| ORB3 VI loop ON, final offline, same | 4.34 / 0.83 (9) | 11.1 / 10 (7) | 26.3 / 1.19 (12) |
| ORB3 VI loop OFF, final offline | 7.26 / 10 (11) | 3.56 / 0.96 (4) | 5.44 / 6.28 (13) |
| ORB3 hi-feature loop ON, causal / final | 3.71 / 2.68 ; 4.79 / 0.17 (8 fail) | 22.1 ; 12.9 / 4.1 | not run |
| ORB3 successful flights only (mean excl. fail, causal ON) | 0.98 (6/22) | 0.83 (1/13) | 1.57 (3/26) |
| DPVO visual, Sim3 ATE causal / final | 0.47 / 0.46 (med 0.14 / 0.13) | 0.21 / 0.19 (med 0.14 / 0.10) | 0.35 / 0.33 (med 0.15 / 0.13) |
| DPV-SLAM visual+loop, Sim3 final | 0.34 (med 0.022) | 0.16 (med 0.12) | n/a (2 flights) |
| DPV-SLAM loop, Sim3 causal | 0.72 (med 0.58) | 2.13 (med 1.91) | n/a |

Frames lost before init (median first valid frame, causal): ORB3 Room 124, w13 460, rest26 472 (hi-feature: 96 / 194); DPVO 7 / 14 / 21. ORB3 final-trajectory first frame is late (maps reset, only last map survives).

Causal penalty (final minus causal, Sim3-free tables): DPVO +0.27 / +0.10 / +0.15 m (Room/w13/rest26); DPV-SLAM Room causal Sim3 0.72 vs final 0.34 (median 0.58 vs 0.02): loop closure only pays offline. ORB3 Room +2.9 m (ON) / +1.8 m (OFF) on the flights where both defined.
Loop ON vs OFF (ORB3, A-variant mean): Room -1.4 m causal / -3.6 m final (ON better on 9/17, 5/12); Forest +4 to +31 m (ON worse, noisy: wrong-place closures / map merges on non-revisiting flights). DPV-SLAM vs DPVO on Room (final Sim3): median 0.133 -> 0.022.

## Revisit statistics (GT, revisit_stats.json)
Room: 22/22 flights revisit >10 s-old places; 65% of frames are within 1 m of a place seen >10 s earlier (path 63 m). Forest: 4% (w13) / 8% (rest26) of frames within 1 m; 2/13 and 5/26 flights have >10% revisits.

## Recommendation
No open-source VI system reached our level: the working metric-scale VIO (ORB3) is 10-100x worse than g38d100 even when anchored at the first valid frame, and DBA-Fusion diverged. So the useful ceiling information is the geometric one from the visual systems (Sim3, scale-free, offline-ish): visual BA reaches ~0.1-0.15 m median on both Room and Forest, i.e. Forest has by far the largest headroom vs g38 (w13 1.09, rest26 0.62 vs ~0.1-0.2 visual BA drift), while Room is already 0.24 and visual drift is 0.13.
- Room proximity loop closure: real potential offline (DPV-SLAM median 0.133 -> 0.022, 65% revisit frames) but (a) causal DPV-SLAM is worse than plain DPVO (0.72 vs 0.47) because corrections arrive after poses are emitted, so in VIOBench it only helps frames after the closure, via a filter-state correction; (b) Room is only ~0.24 m now. Upper bound ~0.1 m on Room flights (~27% of val90) = ~0.03 m overall, realistic fraction of that.
- Forest sliding-window smoother: Forest has almost no loops (loop closure cannot help) and the gap is 0.6-1.1 m vs ~0.15 m geometric drift; causal penalty of a windowed visual BA is small (DPVO +0.10 to +0.15 m). Even recovering 30% of the Forest gap is worth ~0.15-0.3 m on Forest flights, several times the Room loop-closure bound.
=> Forest sliding-window (keyframe BA / smoother) is the bigger achievable win; Room loop closure is secondary and only worth doing as a low-risk gated proximity re-anchor.
Caveats: DPVO numbers are Sim3 (scale freed), so they bound geometry not metric scale; ORB3 failures are init/scale-driven (hi-feature config halves Room failures: 10/22 vs 16/22), so a tuned VIO could do better than shown; rest26 DPV-SLAM and ORB hi were not completed.
