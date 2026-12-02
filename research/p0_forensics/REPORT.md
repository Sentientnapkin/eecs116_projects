# p0_forensics: where does fc2_trackage_g7 lose ATE on val749?

Build analysed: fc2_trackage_g7 = research/r2_trackage/builds/ta_g7_m3_r0 (sha 092c404d). The r6/r5_klt 685 KiB server leader source was NOT found
(searched git all branches 203 commits, research/, gen3/ names/messages); fc2 g7 is the stand-in. Instrumented twin = same source + AUD_STATS=1 + a 'Z' stderr line
(`dump.c`, `build_dump/solution.wasm`): its ATE is bit-identical to the reference on all 60 flights (max |diff| 0.0), so the dump run IS the reference trajectory.
Pool: val749 (749 flights, mean 0.456, median 0.403, from gen3/evals/fa_ta_g7_m3_r0__val749.json). worst30 = 1.09..2.96 m (mean 1.40; 12% of the pool's total ATE sum), median30 = the 30 flights around the median (0.386..0.413).

## Method
- e(t) = p_est - p_gt per frame (unaligned, camera-0 frame, exactly viobench metrics.py); Sim3/RPE/drift-per-metre from `evaluate_trajectory`.
- Kick score: greedily pick up to 3 non-overlapping <=1 s windows whose removal (subtract the error step d[b]-d[a] from frame b onward) lowers ATE most; share3 = 1 - ATE'/ATE. Kick if share3 > 0.6 (spec).
  Null (pure Brownian error, 1200 frames, 300 sims): share3 median 0.46, p95 0.59, 2-3% exceed 0.6; so 0.6 is ~p97 of "gradual".
- Buckets (thresholds from median30 control): A = drift/m > control p75 (0.0069) AND RPE <= control p90 (0.180) AND Sim3/ATE < 0.5; B = RPE > 0.180 AND Sim3/ATE >= 0.5; C = everything else (mixed: elevated RPE but Sim3 << ATE).
- Events per kick window (1 s) from per-frame logs: track_drop (live < 0.6x previous-second median), low_tracks (<8 live), fast_yaw (mean gyro norm > max(2x flight median, 1 rad/s)), A2 re-anchor applied / fired at the frame of the largest single-frame error step (+-2 frames), MSCKF burst (>3x median rows) / starved (zero rows in window), detect refill (>3x median new detections), clone-window change. Base rate = all 1 s windows of the same 60 flights (7020).
  Caveat: MSCKF innovation/NIS was not logged (update gate rejects were identically 0 in these runs), so there is no innovation-based event.

## Results
## overall
| group | n | mean ATE | kick | gradual | A | B | C |
|---|---|---|---|---|---|---|---|
| worst | 30 | 1.40 | 11 | 19 | 6 | 4 | 20 |
| median | 30 | 0.40 | 3 | 27 | 3 | 3 | 24 |

## worst30 by env
| group | n | mean ATE | kick | gradual | A | B | C |
|---|---|---|---|---|---|---|---|
| room | 9 | 1.47 | 6 | 3 | 0 | 3 | 6 |
| warehouse | 8 | 1.34 | 3 | 5 | 6 | 0 | 2 |
| forest | 13 | 1.38 | 2 | 11 | 0 | 1 | 12 |

## median30 by env
| group | n | mean ATE | kick | gradual | A | B | C |
|---|---|---|---|---|---|---|---|
| room | 4 | 0.39 | 0 | 4 | 0 | 2 | 2 |
| warehouse | 16 | 0.40 | 3 | 13 | 3 | 0 | 13 |
| forest | 10 | 0.40 | 0 | 10 | 0 | 1 | 9 |

## worst30 by regime
| group | n | mean ATE | kick | gradual | A | B | C |
|---|---|---|---|---|---|---|---|
| benchmark | 7 | 1.25 | 3 | 4 | 1 | 1 | 5 |
| free-yaw | 23 | 1.44 | 8 | 15 | 5 | 3 | 15 |

## worst30 by start
| group | n | mean ATE | kick | gradual | A | B | C |
|---|---|---|---|---|---|---|---|
| hover | 7 | 1.50 | 0 | 7 | 1 | 1 | 5 |
| mid-flight | 23 | 1.37 | 11 | 12 | 5 | 3 | 15 |

## worst30 bucket means
A 6 ATE 1.37 sim3 0.30 rpe 0.143 dpm 0.0170 dist 83 scale 1.002 rot 2.3 deg share3 0.51
B 4 ATE 1.41 sim3 0.93 rpe 0.424 dpm 0.0163 dist 85 scale 0.915 rot 3.7 deg share3 0.41
C 20 ATE 1.40 sim3 0.48 rpe 0.240 dpm 0.0259 dist 81 scale 0.993 rot 3.0 deg share3 0.53
worst30 ATE mass in kick flights 0.36

## event co-occurrence (fraction of windows): base = all 1 s windows (7020), kick-flight top-3 windows (33, worst30 only), all worst30 top-3 windows (90)
| event | base rate | kick windows | lift | all worst top3 |
|---|---|---|---|---|
| track_drop | 0.12 | 0.18 | 1.5x | 0.13 |
| low_tracks(<8) | 0.14 | 0.39 | 2.9x | 0.21 |
| fast_yaw | 0.21 | 0.21 | 1.0x | 0.19 |
| a2_apply@peak | 0.52 | 0.52 | 1.0x | 0.49 |
| a2_fire@peak | 0.45 | 0.30 | 0.7x | 0.37 |
| msckf_burst | 0.08 | 0.03 | 0.4x | 0.08 |
| msckf_starved | 0.03 | 0.12 | 4.1x | 0.06 |
| refill | 0.05 | 0.09 | 1.8x | 0.04 |
| clone_change | 0.01 | 0.15 | 11.0x | 0.10 |

## startup vs later (top-3 windows, t0<3 s = startup)
worst30 kick flights windows 33 startup(t0<3s) 0.39 median jump m 0.42
worst30 all flights windows 90 startup(t0<3s) 0.21 median jump m 0.36
median30 kick flights windows 9 startup(t0<3s) 0.11 median jump m 0.16
median30 all flights windows 90 startup(t0<3s) 0.11 median jump m 0.18


## largest kicks (worst30, kick flights)
| flight | env | t0 | jump m | d rot deg | live_min | gyro_max | events |
|---|---|---|---|---|---|---|---|
| s3v3va-ro-9300016 | room | 19.3 | 1.36 | 0.2 | 1 | 0.22 | low_tracks(<8),a2_apply@peak,msckf_starved |
| s3v3va-ro-9300092 | room | 26.3 | 1.24 | 0.0 | 0 | 3.12 | track_drop,low_tracks(<8),fast_yaw,a2_apply@peak |
| s3v3va-wa-9300367 | warehouse | 0.0 | 1.03 | 1.3 | 12 | 0.72 | clone_change |
| s3v3va-ro-9300125 | room | 0.1 | 1.00 | 1.6 | 3 | 1.37 | low_tracks(<8),clone_change |
| s3v3va-ro-9300012 | room | 3.3 | 0.97 | -1.7 | 13 | 1.67 | fast_yaw,a2_fire@peak,msckf_burst |
| s3v3va-ro-9300192 | room | 0.0 | 0.96 | 1.2 | 0 | 0.48 | low_tracks(<8),msckf_starved |
| s3v3va-fo-9300587 | forest | 0.5 | 0.68 | 0.8 | 60 | 0.35 | clone_change |
| s3v3va-ro-9300290 | room | 3.6 | 0.64 | -0.1 | 10 | 2.85 | fast_yaw,a2_fire@peak |
| s3v3va-fo-9300452 | forest | 0.4 | 0.63 | 0.9 | 60 | 0.40 | clone_change |
| s3v3va-wa-9300319 | warehouse | 1.4 | 0.55 | 1.6 | 60 | 0.62 | a2_apply@peak |
| s3v3va-wa-9300313 | warehouse | 1.7 | 0.39 | 0.4 | 33 | 0.69 | a2_fire@peak |


## non-startup kick windows in worst30 kick flights: n=20
  s3v3va-ro-9300016 room t0=19.3 peak=19.3 jump=1.36 drot=0.2 live_min=1 gyro_max=0.22 low_tracks(<8),a2_apply@peak,msckf_starved
  s3v3va-ro-9300092 room t0=26.3 peak=26.3 jump=1.24 drot=0.0 live_min=0 gyro_max=3.12 track_drop,low_tracks(<8),fast_yaw,a2_apply@peak
  s3v3va-ro-9300012 room t0=3.3 peak=3.7 jump=0.97 drot=-1.7 live_min=13 gyro_max=1.67 fast_yaw,a2_fire@peak,msckf_burst
  s3v3va-ro-9300016 room t0=3.3 peak=3.8 jump=0.81 drot=0.7 live_min=1 gyro_max=0.27 low_tracks(<8),a2_apply@peak,msckf_starved
  s3v3va-ro-9300290 room t0=3.6 peak=3.6 jump=0.64 drot=-0.1 live_min=10 gyro_max=2.85 fast_yaw,a2_fire@peak
  s3v3va-ro-9300290 room t0=7.3 peak=7.7 jump=0.45 drot=-0.1 live_min=16 gyro_max=3.96 fast_yaw,a2_fire@peak,refill
  s3v3va-ro-9300092 room t0=48.8 peak=49.3 jump=0.44 drot=0.4 live_min=0 gyro_max=0.79 track_drop,low_tracks(<8),a2_apply@peak
  s3v3va-wa-9300319 warehouse t0=23.5 peak=24.4 jump=0.42 drot=0.6 live_min=55 gyro_max=0.64 a2_apply@peak
  s3v3va-ro-9300012 room t0=47.8 peak=48.0 jump=0.41 drot=0.1 live_min=1 gyro_max=1.58 low_tracks(<8),a2_fire@peak
  s3v3va-ro-9300192 room t0=4.4 peak=5.3 jump=0.34 drot=2.7 live_min=24 gyro_max=0.59 a2_apply@peak
  s3v3va-ro-9300125 room t0=32.4 peak=32.8 jump=0.32 drot=0.9 live_min=4 gyro_max=2.23 track_drop,low_tracks(<8),fast_yaw,a2_apply@peak
  s3v3va-wa-9300319 warehouse t0=3.9 peak=4.3 jump=0.31 drot=0.4 live_min=59 gyro_max=0.32 a2_apply@peak
  s3v3va-ro-9300012 room t0=4.9 peak=5.3 jump=0.30 drot=-0.1 live_min=4 gyro_max=1.86 track_drop,low_tracks(<8),fast_yaw,a2_apply@peak,refill
  s3v3va-fo-9300452 forest t0=16.3 peak=16.6 jump=0.29 drot=0.4 live_min=60 gyro_max=0.93 a2_fire@peak
  s3v3va-fo-9300452 forest t0=29.2 peak=29.2 jump=0.29 drot=0.4 live_min=55 gyro_max=0.41 a2_fire@peak
  s3v3va-fo-9300587 forest t0=3.8 peak=4.4 jump=0.27 drot=0.0 live_min=54 gyro_max=0.88 a2_apply@peak
  s3v3va-ro-9300092 room t0=18.3 peak=18.6 jump=0.27 drot=0.3 live_min=5 gyro_max=1.82 low_tracks(<8),a2_fire@peak
  s3v3va-ro-9300125 room t0=46.4 peak=47.3 jump=0.25 drot=1.2 live_min=7 gyro_max=0.90 track_drop,low_tracks(<8),a2_apply@peak,refill
  s3v3va-wa-9300313 warehouse t0=9.0 peak=9.9 jump=0.24 drot=0.1 live_min=59 gyro_max=0.71 a2_apply@peak
  s3v3va-wa-9300367 warehouse t0=8.0 peak=8.6 jump=0.22 drot=-0.4 live_min=38 gyro_max=0.37 a2_fire@peak
non-startup event counts {'a2_fire@peak': 8, 'fast_yaw': 6, 'msckf_burst': 1, 'track_drop': 5, 'low_tracks(<8)': 9, 'a2_apply@peak': 12, 'refill': 3, 'msckf_starved': 2}

## worst30 per flight
| flight | env | ATE | sim3 | RPE | dpm | share1 | share3 | type | bucket | t0 of top kick |
|---|---|---|---|---|---|---|---|---|---|---|
| s3v3va-ro-9300016 | room | 2.96 | 1.16 | 0.495 | 0.054 | 0.33 | 0.74 | kick | C | 19.3 |
| s3v3va-fo-h9500100 | forest | 2.30 | 0.40 | 0.191 | 0.049 | 0.12 | 0.33 | gradual | C | 12.1 |
| s3v3va-fo-h9500112 | forest | 1.91 | 0.79 | 0.184 | 0.060 | 0.14 | 0.36 | gradual | C | 38.7 |
| s3v3va-fo-9300565 | forest | 1.63 | 1.01 | 0.235 | 0.025 | 0.16 | 0.38 | gradual | B | 1.2 |
| s3v3va-wa-9300377 | warehouse | 1.63 | 0.25 | 0.155 | 0.008 | 0.17 | 0.39 | gradual | A | 3.2 |
| s3v3va-wa-9300410 | warehouse | 1.54 | 0.29 | 0.120 | 0.029 | 0.16 | 0.39 | gradual | A | 3.1 |
| s3v3va-ro-9300254 | room | 1.52 | 1.24 | 0.824 | 0.004 | 0.09 | 0.10 | gradual | B | 3.3 |
| s3v3va-fo-9300471 | forest | 1.45 | 0.40 | 0.193 | 0.023 | 0.12 | 0.31 | gradual | C | 14.6 |
| s3v3va-wa-9300402 | warehouse | 1.40 | 0.36 | 0.121 | 0.021 | 0.15 | 0.33 | gradual | A | 17.9 |
| s3v3va-ro-9300290 | room | 1.39 | 0.31 | 0.298 | 0.020 | 0.39 | 0.73 | kick | C | 3.6 |
| s3v3va-fo-9300495 | forest | 1.36 | 0.55 | 0.246 | 0.031 | 0.18 | 0.31 | gradual | C | 0.6 |
| s3v3va-ro-9300259 | room | 1.36 | 0.73 | 0.282 | 0.022 | 0.24 | 0.53 | gradual | B | 9.9 |
| s3v3va-ro-9300224 | room | 1.31 | 0.64 | 0.342 | 0.023 | 0.49 | 0.55 | gradual | C | 7.3 |
| s3v3va-wa-9300423 | warehouse | 1.29 | 0.34 | 0.158 | 0.011 | 0.33 | 0.53 | gradual | A | 9.4 |
| s3v3va-ro-9300192 | room | 1.28 | 0.26 | 0.234 | 0.017 | 0.50 | 0.72 | kick | C | 0.0 |
| s3v3va-wa-9300367 | warehouse | 1.27 | 0.38 | 0.238 | 0.010 | 0.56 | 0.64 | kick | C | 0.0 |
| s3v3va-fo-9300587 | forest | 1.25 | 0.32 | 0.193 | 0.020 | 0.46 | 0.69 | kick | C | 0.5 |
| s3v3va-fo-9300570 | forest | 1.24 | 0.53 | 0.270 | 0.013 | 0.22 | 0.51 | gradual | C | 29.8 |
| s3v3va-fo-9300461 | forest | 1.23 | 0.51 | 0.181 | 0.022 | 0.17 | 0.43 | gradual | C | 12.7 |
| s3v3va-wa-9300313 | warehouse | 1.23 | 0.30 | 0.144 | 0.014 | 0.30 | 0.68 | kick | A | 1.7 |
| s3v3va-wa-h9500096 | warehouse | 1.20 | 0.33 | 0.207 | 0.023 | 0.23 | 0.44 | gradual | C | 4.2 |
| s3v3va-fo-9300532 | forest | 1.20 | 0.45 | 0.197 | 0.025 | 0.18 | 0.52 | gradual | C | 17.7 |
| s3v3va-ro-9300125 | room | 1.20 | 0.31 | 0.230 | 0.024 | 0.58 | 0.71 | kick | C | 0.1 |
| s3v3va-wa-9300319 | warehouse | 1.13 | 0.27 | 0.162 | 0.018 | 0.44 | 0.74 | kick | A | 1.4 |
| s3v3va-ro-9300092 | room | 1.13 | 0.73 | 0.356 | 0.014 | 0.54 | 0.61 | kick | B | 26.3 |
| s3v3va-ro-9300012 | room | 1.12 | 0.47 | 0.293 | 0.023 | 0.51 | 0.65 | kick | C | 3.3 |
| s3v3va-fo-9300452 | forest | 1.12 | 0.30 | 0.186 | 0.015 | 0.37 | 0.65 | kick | C | 0.4 |
| s3v3va-fo-9300588 | forest | 1.10 | 0.39 | 0.259 | 0.010 | 0.14 | 0.41 | gradual | C | 1.0 |
| s3v3va-fo-9300451 | forest | 1.10 | 0.48 | 0.196 | 0.015 | 0.23 | 0.53 | gradual | C | 0.7 |
| s3v3va-fo-h9500117 | forest | 1.09 | 0.56 | 0.172 | 0.041 | 0.19 | 0.45 | gradual | C | 8.9 |

## Findings
1. Mostly gradual: 19/30 worst flights gradual (median share3 0.52 vs null 0.46, control 0.42); only 11/30 (37%) kick-dominated, carrying 36% of the worst30 ATE sum. Control: 3/30 kick.
2. Kicks are a ROOM problem (6/9 room, 3/8 warehouse, 2/13 forest) and a mid-flight-start problem (11/23 mid-flight vs 0/7 hover). Forest worst flights are gradual drift (11/13), drift/m 0.01-0.06.
3. Buckets: A (clean-RPE drift, Sim3<<ATE) = 6 flights, 6 of 8 warehouse worst (scale ~1.002: slow bias/heading drift); B (high RPE and Sim3 high, scale 0.92) = only 4 (3 room, 1 forest); C (mixed) = 20. Pure "B" tracking/scale breakdown is rare; most worst flights are elevated-RPE drift that Sim3 removes (Sim3/ATE ~0.35).
4. Kick causes: 39% of kick windows are startup (t0<3 s, mid-flight start; coincide with the clone window filling to 8 - initial velocity/attitude transient; clone_change 11x lift); largest 0.9-1.0 m (ro-9300125, ro-9300192, wa-9300367). Later kicks: visual starvation in rooms: live tracks collapse to 0-1 (low_tracks 2.9x lift, msckf_starved 4x lift; ro-9300016 t=19.3 jump 1.36 m, gyro only 0.22 rad/s, live 1; ro-9300092 t=26.3 1.24 m, live 0 + 3.1 rad/s), and fast yaw (6/20 non-startup kicks, gyro 1.6-4 rad/s: ro-9300290, ro-9300012), often with an A2 fire. A2 re-anchor timing is NOT discriminative (applied at the peak in 52% of all windows and of kick windows). MSCKF bursts and refills are not elevated.
5. Forest/warehouse gradual flights have no single-event signature (live_min 55-60 in their kicks), so event-targeted fixes (track loss, fast yaw, startup) address mainly room.

## Reproduce
- `research/p0_forensics/dump.c` = ta_g7_m3_r0 solution.c + Z line + lc_applied counter. Build: `cd research/r2_trackage && python3 mk2.py p0dump "<flags.txt of ta_g7_m3_r0> AUD_STATS=1" ../p0_forensics/dump.c`, moved to `build_dump/` (wasm sha prefix 49df3315).
- Pool: symlinks to gen3/pools/val749 zips (`selected.json`, `pool/`). Eval: `cd gen3; venv-teacher/bin/python -B evalpool.py p0_dump research/p0_forensics/build_dump/solution.wasm research/p0_forensics/pool 24`.
- Analysis (viobench venv, PYTHONPATH=/dev/shm/sebastian-vio/viobench): `python -B analyze.py` (flights.json, traj/*.npz), `python -B analyze2.py > analysis.out` (kicks.json), `null.py`.
