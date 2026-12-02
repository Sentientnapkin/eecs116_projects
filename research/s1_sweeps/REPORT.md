# S1 sweeps report
Base g38d100 (tav.c, sha 706dac8a reproduced from patched tav_s1.c; S1_<NAME> overrides). Scorer: twin_score3 (gain 2.383 for g38d100, ref reproduced 0.332/4.80M). Wasm path only (native build not viable: tav.c uses wasm_simd128 intrinsics; twin_72 wasm eval is ~40 s anyway). JIT cache redirected from full /dev/shm.
Resolution: ABI allows frame_width 320 or 640 only (no downsample below 320 from the host); tav.c is hard-wired to 320x240 (IMG_W, 128x/64x net resamplers, SIMD); 640 and 160x120 not attempted (port needed).

## Sweep A (227 runs, sweepA_results.jsonl)
Lean (peak floor): median fuel ~1.2M even at GOV_B 0.6M (fixed IMU/cov/pyramid cost), max ~1.6-2.5M. Frontier (3-rep, twin cal mean @ server-est peak -> gain): 3.56M/0.494 -> 0.89; 2.19M/0.563 -> 0.42; 1.97M/0.574 -> 0.35; 1.6M -> 8.4 m (broken). No lean point beats any live baseline meaningfully; g38d100 (0.332@4.8M, 2.38) dominates.
Uncapped (GOV_B 1e9, grid 12x8..20x12, KLT_R 4-6, LEVELS 2-3, EDGE_N, DET_STRIDE 1): 3-rep 0.322@12.1M gain 2.23; 0.318@16.6M 2.18; 0.309@19.1M 2.23; 0.303@19.5M 2.28 (best single rep 2.44 @18M/0.293). All below g38d100 2.38: extra fuel buys only ~3 cm.
## Sweep B (506 TPE trials, 25 params, 1 rep, obj=cal+0.25 tail5, peakS<=5.9 penalty)
Ranges: DETECT_MIN_SCORE 30-600 log, PIXEL_STD .45-.85, KLT_MIN_EIG .7-5 log, KLT_MAX_ERR 12-45, KLT_ITERS 3-9, MAX_CLONES 6-10, MAX_OBS 7-14, MIN_OBS 2-4, AN_DTH 2-8, AN_CEF 4-9, CHI2_Z 1.2-2.4, TRI_MIN_EIG 1e-7..1e-5 log, GYRO_NOISE .04-.12, ACCEL_NOISE .15-.5, GYRO_BIAS_WALK 2e-4..2.5e-3 log, ACCEL_BIAS_WALK 3e-4..4e-3 log, LV_PSCALE .8-2.5, LV_PERIOD 6-20, VVP_SIG 1.5-5, EDGE_PIX .15-.9 log, EDGE_RMAX .5-1.5, MAX_UPDATE_FEATURES 10-32, FC_RMAX .4-1.2, GOV_B 3.0-4.8e6, row-cost scale 0.8-1.3.
Top-20 re-run 3 reps (sweepB_top20.json): twin gains 2.33-2.67 (g38d100 2.38). Diverse basins to val749 3 reps (weighted, g38d100 0.4112, peak 5.78M):
- B149: twin gain 2.605 (cal .312, peak 5.06M), val749 plain 0.4186 weighted 0.4040 (R/W/F .301/.416/.597), peak 6.16M -> PASSES both gates.
- B155: 2.606, val weighted 0.4475 FAIL. B246: 2.60, 0.4572 FAIL. B319: 2.646, 0.4434 FAIL (Room regresses .365-.39 vs .277: twin overfit, as warned).
Winner B149 (modest: -0.7 cm weighted val749, -1.7 cm twin cal; val Rooms +2.4 cm, W/F better). Builds: s1_sweeps/final/s1B149_r{0,1,2}/solution.wasm, sha256[:16] 6527cf95b58da71e / 3d267ced87249552 / 4c811df92ffb4440 (PIXEL_STD x1/1.01/0.99); flags in flags.txt next to each; viobench check ok (r0).
