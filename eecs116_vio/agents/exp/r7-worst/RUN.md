# r7-worst: remove the discrete failure events behind the worst server episodes

Starting point: `exp/r5-deadskip/r5kc.wasm` (sha 584c2639..., server 0.391 m @ 2.75M). Copied from `exp/r6-ate`: `r6.c`, `r6x.c`
(r5kc with -D-overridable flags; default build = r5kc), `mk6.sh` / `bld.sh` (workspace `~/ws_r7worst`), the eval tools (`r7tools/es.sh`,
`cand.sh`, `batch.sh`, `summ.py`), r5kc / nudge base results (`results/r5kc__*`, `results/nudge_*`).
No training of any kind (only filter logic and settings change), so there is no training set to leak-check; every evaluation pool
is leak-checked below. twin120 flights were used only for diagnosis (set_tilt), never for selection.

## Sources
- `r7.c` = `python r7tools/patch_r7.py r6x.c r7.c`. All R7 switches default off: `bash mk6.sh r7.c out.wasm ""` -> sha 584c2639... (= r5kc).
  - `R7_TG / R7_TT / R7_TS`: gyro-gated tilt inflation for in-flight starts (see Finding 1).
  - `R7_FG` + `R7_FGC / R7_FGTH / R7_FGN`: scene gate (green chroma + texture of frames 1..R7_FGN, probe.c statistics, subsampled);
    while it is on, forest-specific periodic net re-anchor settings `R7_F_PERIOD / R7_F_GAP / R7_F_PSCALE / R7_F_LVZ / R7_F_LVXY`.
- Diagnosis builds only: `r7tools/patch_dbg.py` (R7_DBG per-stage velocity dump), `r7tools/patch_ndbg.py` (R7_NDBG net-measurement dump).

## Diagnosis commands (WSL, H = this folder under /mnt/c)
```bash
python3 tools/calib.py ~/data/agents/r5v_tw 2          # server ATE vs twin ATE per episode (r5kc per-flight outputs of r5-deadskip)
python3 tools/diag.py diag_r5kc.json 2 ~/data/agents/r5v_tw ~/data/agents/r5v_h52   # error vs time per flight
python3 r7tools/tilt.py tilt0.json $(cat r7tools/diagnames.txt)    # initial tilt error of the specific-force alignment
python3 r7tools/tiltp.py tiltp.json $(cat r7tools/diagnames.txt)   # IMU predictors of it
bash r7tools/fdec.sh -fo-                                # forest error decomposition (yaw / rotation / translation / z)
bash agents/heavy.sh bash r7tools/dbgrun.sh r7d.c "-DR7_DBG=1" ~/data/agents/r7d s3v3tr-ro-9305269 s3v3te-ro-9300649 s3v3tr-ro-9304585
bash agents/heavy.sh bash r7tools/dbgrun.sh r7n.c "-DR7_NDBG=1" ~/data/agents/r7n $(cat r7tools/fowa_ids.txt); python3 r7tools/nan.py ~/data/agents/r7n
bash agents/heavy.sh bash r7tools/dbgrun.sh r7.c "-DR7_FG=1 -DR7_FGDBG=2 -DR7_FGN=20" ~/data/agents/r7g2 $(cat r7tools/cal_ids.txt); bash r7tools/g7.sh r7g2
```

## Calibration (step 1): do twins rank the server episodes?
`tools/calib.py` on r5kc per-flight outputs `~/data/agents/r5v_tw` (5 twins per episode, episode index from `probe_decoded.json` order).
Spearman(server ATE, twin mean) = 0.22, (server, twin median) = 0.53. Per scene server / twin mean / twin median: room 0.277 / 0.551 / 0.441,
warehouse 0.405 / 0.427 / 0.394, forest 0.608 / 0.562 / 0.517. Forest twins calibrate well; room twins are inflated by start-up failures
(below) that the server rooms mostly do not show. 3cc7 (ep 8) twins: 0.25 1.11 0.47 1.53 0.92 (rank 2 of 24).

## Findings (step 2)
**1. Rooms: in-flight-start tilt failure (discrete, clear mechanism).** `initialize()` aligns gravity with the mean specific force of the
first IMU window. On an accelerating in-flight start that vector is off by the drone's real tilt: 29-42 deg on the worst local start-up failures
(`r7tools/tilt.py`, 172 twin+heldout flights: tilt0 > 20 deg on 10 flights, mean ATE 0.96 vs 0.50; 35 of 87 room flights > 10 deg).
MOVE_TILT_STD is 0.15 rad, so the filter trusts the wrong tilt; NS_HOLD and track build-up leave 0 vision updates for ~2 s (R7_DBG dump of
s3v3te-ro-9300649: no "vis" velocity change before frame 44), gravity leaks at 3-6 m/s^2, velocity reaches 4-5 m/s while the drone is at rest,
the 1.5 s net re-anchor resets velocity but a 1-3 m position offset stays for the whole flight (9300649 ATE 1.31, 9304585 2.54, 9305269 1.81).
Gyro rms of the first 0.5 s predicts tilt0 > 15 deg with AUC 0.94 (first 0.05 s: 0.75; |f|-g: 0.76) (`r7tools/tiltp.py`).
**2. Forest: smooth drift, not discrete events.** `r7tools/fdec.sh -fo-` (38 forest flights): raw 0.604, best yaw about origin 0.579,
best 3D rotation 0.514, best translation 0.400, z-rms 0.37 (38 % of MSE vertical, but rooms 43 %, warehouse 30 %); |error| grows steadily
0.33 m at 1 s -> 0.84 m at 60 s, z wanders with sign changes. Scale is fine (sim3 scale |1-s| ~1 %). Net re-anchor check (R7_NDBG,
`r7tools/nan.py`, 27 forest flights, 2919 net measurements): net velocity error rms 0.18/0.23/0.23 m/s vs the filter's own velocity at
frame K 0.09/0.05/0.10; per-flight net bias rms up to 0.10 m/s, but the filter's per-flight velocity bias is only 0.013-0.024 m/s and
barely follows the net (slope 0.13 / 0.02 / -0.01), so the re-anchors are not the forest drift source.
**3. Scene gate.** Guest-side green chroma G/(R+G+B) of frames 1-20 (`R7_FG`, probe.c statistic, subsampled; calibration build traps
after frame 20): forest 0.360-0.390 (67/67), room <= 0.350, warehouse <= 0.337 (89 flights); server probe: forest 0.355-0.366, others <= 0.335.
Threshold 0.355. Texture (grad2) overlaps locally and is not used (R7_FGTH=0).

## Fixes tried (multi-draw: as-is / _a PIXEL_STD 0.606 DMS 1010 / _b 0.594 / 990 vs r5kc / nudge_a / nudge_b)
Base caveat: the r5kc draw is again ~5.5 % worse than its nudges on forest (fo67: r5kc 0.6605, nudge_a 0.623, nudge_b 0.627), so single
draws vs r5kc are biased toward "better".
| candidate | flags (r7.c, or r6x.c for MOVE_TILT_STD) | set | draws d% | mean | verdict |
|---|---|---|---|---|---|
| tilt35 / tilt60 | MOVE_TILT_STD=0.35 / 0.6 (all moving starts) | set_tilt (57, diagnosis, 44 twins) | -6.6 / -8.5 (tilt>20: 0.96 -> 0.64 / 0.63; tilt<10: 0.53 -> 0.61 / 0.56) | | hurts low-tilt flights |
| tilt35 | same | pool2 | +5.6 (ro -3.6, wa +12, fo +6.4) | | worse |
| gt08 / gt08s6 | R7_TG=0.8 (0.5 s window) R7_TS=0.35 / 0.6 | set_tilt | +0.7 / -5.0 | | inflating at 0.5 s is too late |
| gt0 / gt0s5 | R7_TG=0.7 R7_TT=0 (step-1 gyro) R7_TS=0.35 / 0.5 | set_tilt | -11.4 / -9.2 (tilt>20 0.96 -> 0.59 / 0.55, others unchanged) | | mechanism works |
| **gt0** | R7_TG=0.7 R7_TT=0 R7_TS=0.35 | heldout | +1.3 +4.6 +2.9 | **+2.9 % [-5.4,+14.1]** | rejected |
| gt0 | same | pool2 | -3.4 +0.2 +2.0 | -0.5 % [-4.7,+3.0] | |
| gt0s25 / gt0s30 / gt9 | R7_TS=0.25 / 0.30, R7_TG=0.9 | set_gated (47 gated flights) | -13.1 / -8.5 / -6.1 (gt0: -14.2) | | single draw only |
| f_lvp6 | forest: R7_F_PERIOD=6 R7_F_GAP=5 R7_F_PSCALE=1.7 | fo67 | -8.9 +1.2 +1.9 | -2.1 % [-6.1,+2.1] | n.s. |
| f_lvz07 / f_weak / f_lvp4 | R7_F_LVZ=0.7 / R7_F_PSCALE=2.7 / PERIOD 4 GAP 3 PSCALE 2.1 | fo67 | -3.2 / -3.8 / -2.8 (vs biased r5kc) | | ~0 vs nudges |
| f_lvp6z | f_lvp6 + R7_F_LVZ=0.7 | fo67 | -8.9 +0.8 -0.2 | -2.9 % [-7.2,+1.5] | n.s.; peak x1.031 (2.86M) |
gt0 fixes the tilt failures (heldout 9300649 1.31 -> 0.77 on both draws) but creates new blow-ups on gated low-tilt flights
(heldout s3va-ro-9010175 0.26 -> 1.57 / 1.39, s3te-wa-9010951 0.92 -> 1.07 / 2.04), so it does not pay on heldout/pool2.

## Deliverable
`r7-worst.wasm` (copy `r7.wasm`) = forest-gated f_lvp6, sha256 6b79c4172c12af912e1d988db6fc49514f56bface7f0c9a9aa6aaa7e19dd4601, viobench check ok.
```bash
# WSL, H = this folder under /mnt/c; mkfinal.sh regenerates r7.c from r6x.c, cmp's it with the committed r7.c, builds (mk6.sh = r5kc config), checks
bash $H/mkfinal.sh "R7_FG=1 R7_FGN=20 R7_FGC=0.355 R7_FGTH=0 R7_F_PERIOD=6 R7_F_GAP=5 R7_F_PSCALE=1.7" $H/r7-worst.wasm
bash $H/r7tools/es.sh $H/r7-worst.wasm r7final $H/sets_heldout_s3.txt; bash $H/r7tools/es.sh $H/r7-worst.wasm r7final $H/pool2_s3v3te64.txt
```
(`r7tools/final.sh` runs these three.) Default `r7.c` build reproduces r5kc (sha 584c2639...).
Checks: on heldout_s3 and pool2 exactly the forest flights change (8/8 and 19/19, gate fires on all of them and on no other flight);
every non-forest flight has the r5kc ATE bit for bit and peak ratio <= 1.00001; set peak 2,808,035 (r5kc 2,808,024) / 2,767,882 (2,773,130).
Pool2 forest results equal the forced-gate f_lvp6 run. As-is draw: heldout 0.5865 -> 0.5716, pool2 0.5477 -> 0.5375 (both vs the unlucky r5kc
draw). Expected effect from the 3-draw forest test: forest -2.1 % [-6.1, +2.1] (not significant) -> about -0.8 % of the total mean.
Recommendation: not worth an upload over govb44; the forest knobs I tried are all inside the nudge noise.

Evaluation sets (no training involved): heldout_s3 (52, 0 twin120, 0 trainall4), pool2 (64, 0 / 0), set_fonew40 (40 forest test-split
flights fetched with `python3 probe/match/fetch.py stage3/manifest_new.csv r7tools/fofetch_ids.txt 4`, random.Random(20261129) sample of
265 eligible; 0 / 0), set_fo67 = forest of heldout + pool2 + fonew40 (0 / 0). Diagnosis-only sets: set_tilt (57: 44 twin120, 40 trainall4),
set_gated (47: 19 twin120). `agents/leak_check.py` reports "clean" for all of them, but it subtracts the --exclude list before looking
for twins, so the counts above (own script) are the real overlap.


