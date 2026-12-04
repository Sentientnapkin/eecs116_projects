# r6-ate: lower mean ATE at the r5kc fuel level

Starting point: `exp/r5-deadskip/r5kc.wasm` (sha 584c2639..., bit-identical to the uploaded best: server 0.391 m @ 2.75M, area 4.189).
Copied here: `r5.c`, `mk.sh`/`bld.sh` (workspace renamed to `~/ws_r6ate`), `tools/`, `src/`, `r5kc.wasm`, r5's RUN.md as `RUN_r5.md`.
No training of any kind is done in this experiment (only filter settings change), so there is no training set to leak-check;
the evaluation pools are leak-checked against the twin exclusion below.

## Sources (all reproduce r5kc bit for bit with default switches)
- `r6.c` = `r5.c` with the top flag block (lines 4-26) wrapped in `#ifndef` so `-D` can override it (python snippet in
  `r6tools/mk_r6.py`). `bash mk6.sh r6.c out.wasm` -> sha 584c2639... = r5kc.
- `r6x.c` = `python3 r6tools/patch_r6x.py r6.c r6x.c`: `#ifndef` guards on MIN_OBS / MIN_DEPTH / CHI2_Z, and the `R6_LV` switch
  (periodic net re-anchor sigma x `R6_LVDEEP` while the depth EMA > `R6_DTH`, body-z axis x `R6_LVZ`). Default build sha 584c2639... = r5kc.
- `mk6.sh SRC OUT "-D..."` always adds `-DR5_PRE=0` (the r5kc configuration) and r5's `-mllvm` flags.

## Evaluation
- `r6tools/es.sh WASM TAG SETFILE` = copy of `agents/eval_set.sh` that writes `results/TAG__<set>.json` here (all metrics kept).
- `r6tools/cand.sh NAME "DEFS" SRC SETS` builds `cands/NAME.wasm`, runs `viobench check`, evaluates; `r6tools/batch.sh FILE` runs a list
  (`b*.txt`, one `NAME|DEFS|SRC|SETS` per line). Run as `wsl.exe bash $H/r6tools/batch.sh $H/b2.txt` (H = this folder in /mnt/c).
- Pools: heldout_s3 (52, `sets_heldout_s3.txt` = copy of `agents/sets/heldout_s3.txt`) for screening; pool 2 = `pool2_s3v3te64.txt`.
- Nudge draws: every candidate is run at 3 nudges: as is, `_a` (+PIXEL_STD=0.606 DETECT_MIN_SCORE=1010) and `_b` (0.594 / 990),
  and compared with r5kc / nudge_a / nudge_b at the same nudge (`python r6tools/summ.py heldout NAME ...`).

## Pool 2 (confirmation set)
`pool2_s3v3te64.txt`: 64 v3 test-split flights from `stage3/manifest_new.csv` (quality ok), stratified room 20 mid-flight / 6 hover,
warehouse 14 / 5, forest 14 / 5, `random.Random(20261129).sample` per cell over the sorted ids, after removing trainall4
(`git show origin/main:gen3/agents/smallnet/lists/trainall4.txt`), twin120, `stage3/ids_twin_all.txt`, `stage3/ids_excl_nb_twin.txt`,
heldout_s3 and the teammate tuning pools (val749, v1val_keep(_120), v3val_keep(_358) on origin/main). s3match had only 12 flights left
outside these lists, so the 64 were downloaded with `python3 probe/match/fetch.py stage3/manifest_new.csv r6tools/pool2_ids.txt 4`
(sha256-checked against the manifest) into `~/data/s3match`.
```
python leak_check.py exp/r6-ate/pool2_s3v3te64.txt --exclude ../stage3/ids_excl_nb_twin.txt
exp/r6-ate/pool2_s3v3te64.txt: 65 flights, 0 twin flights  clean      (65 = 64 + the comment line)
```

## Results
Every row: candidate vs base at the same nudge (draw order: as-is, _a, _b[, _c = 0.603/1005, _d = 0.597/995]), d% of the
mean ATE; "N-draw" = per-flight mean over draws, flight-bootstrap 95 % CI; peak = max per-flight fuel over the draws vs base.
Full output: `r6tools/summary_heldout.txt`, `r6tools/summary_pool2.txt` (`python r6tools/summ.py heldout|pool2 NAMES`).

**Caveat on the protocol's single-run screen:** the r5kc draw itself is ~5-6 % worse locally than its nudges on BOTH pools
(heldout r5kc 0.5865 vs nudges 0.5565 / 0.5561 / 0.5691 / 0.5376; pool2 0.5477 vs 0.5127 / 0.5160 / 0.5084 / 0.5408), so
"d vs r5kc <= -3 %" passes almost anything (most n0 columns below are -5..-12 %). Decisions use the multi-draw means.

| candidate | -D flags (on r6x.c) | heldout draws d% | heldout mean | pool2 | peak (heldout) | verdict |
|---|---|---|---|---|---|---|
| lvdeep | R6_LV=1 R6_LVDEEP=0.74 (net re-anchor full weight when depth EMA > 4 m) | +0.2 -1.3 +0.1 | -0.3 % | | x0.99 | dead |
| lvz07 | R6_LV=1 R6_LVZ=0.7 (more weight on body-z / vertical) | -9.2 -2.6 +4.6 | -2.5 % | | x0.99 | noise |
| lvp6 | LV_PERIOD=6 TC_GAP=5 LV_PSCALE=1.7 (denser re-anchors) | +0.0 +3.6 +5.3 | +2.9 % | | x1.03 | worse |
| lvp20 | LV_PERIOD=20 TC_GAP=19 LV_PSCALE=1.09 | +0.5 -1.7 +5.3 | +1.3 % | | x1.00 | worse |
| mdep80 | MAX_DEPTH=80 | -5.1 -0.7 +8.1 | +0.7 % | | x1.00 | dead |
| chi99 | CHI2_Z=2.326 (99 % feature gate) | +2.5 -0.3 +4.7 | +2.2 % | | x1.00 | worse |
| minobs4 | MIN_OBS=4 | -3.3 +1.2 +2.0 | -0.1 % | | x1.01 | dead |
| govb40 | GOV_B=4.0e6 | -7.2 +3.7 -1.5 | -1.8 % | | x1.10 | n.s. |
| govb42 | GOV_B=4.2e6 | -11.9 +5.5 +3.1 | -1.3 % | | x1.14 | n.s. |
| **govb44** | **GOV_B=4.4e6** | -12.4 -7.6 -8.7 -0.0 -1.9 | **-6.2 % [-10.5,-1.6]** | -11.1 -7.5 -2.8 -0.9 +2.5 = **-4.0 % [-8.8,+0.9]** | x1.23 (pool2 x1.31) | best; above the 2.8M cap |
| govb48 | GOV_B=4.8e6 | -11.6 -3.7 -5.0 | -6.9 % | | x1.40 | too much fuel |
| govb56 | GOV_B=5.6e6 | -14.5 -6.1 -3.7 | -8.2 % | | x1.59 | too much fuel |
| gcrow60 | GC_ROW=60e3 (rows charged at 60k instead of 105k) | -8.1 -3.6 -3.3 | -5.1 % | | x1.78 | row spikes |
| grows44 | R6_GBR=4.4e6 (extra budget for MSCKF rows only) | -9.8 +0.3 -0.1 | -3.3 % | | x1.19 | weak |
| netb08 | AN_NETB=0.8e6 (extra budget for net micro-steps only) | -7.4 +5.8 +2.7 | +0.2 % | | x1.18 | dead |
| g44rc20 | GOV_B=4.4e6 ROWCAP=20 | -7.4 -4.1 -5.0 | -5.6 % | -8.0 +4.8 +2.9 = -0.3 % | x1.18 | fails pool2 |

Nothing at <= 2.8M passes (all within the nudge noise). The ATE lever found is the governor budget: the governor's cost model
(GC_ROW 105k per row, etc.) predates the r1-r4 kernel speed-ups, so gov_used saturates at 3.6M on ~55 % of frames while the real
fuel of those frames is only 1.8M median (r4 PROF data `~/data/agents/r5p_prof`, `r6tools/govsat.py`, `govfit.py`: real cost per
row ~41k). Raising GOV_B lets every saturated frame do more (rows, detection, map, net); the gain needs the whole budget
(rows-only or net-only extras give little). The peak frames are not row-heavy at 3.6M (top 0.5 % frames: 12.8 rows vs 11.8
average, more detection cells and net micro-steps; R6_DBG build `dbg36`, `r6tools/dbgan.py`), so no cheap cap held the peak.

Peak of govb44: heldout 3,473,539 (r5kc 2,808,024), pool2 3,749,644 (r5kc 2,773,130; nudge_d 2,855,014); per-flight peak ratio
median 1.19-1.22, p90 1.27-1.30, max 1.43 (`results/*.json`). Est. server: 2.75M x ~1.27 = ~3.5M.
Price (`area_gain.py`, base 4.189 at 2,751,706 / 0.3908): x1.27 & -3 % -> 4.318 (+0.13); x1.27 & -4.5 % -> 4.456 (+0.27);
x1.30 & -4 % -> 4.395 (+0.21); break-even at x1.30 is -1.8 %. Excluding the biased r5kc draw, govb44 is -4.5 % (heldout,
4 draws) and -2.1 % (pool2, 4 draws), so the expected gain is positive but small against the ±5 % server draw noise.

## Deliverables
- `r6-ate.wasm` = `cands/govb44.wasm`: `bash mk6.sh r6x.c r6-ate.wasm "-DGOV_B=4.4e6"`, sha256 b995f8869c809de8b9b706bac33987a0c7cf023ce7fe14343fd069fd1bf7c298, viobench check ok.
- `nudge_draw.wasm` = `cands/nudge_b.wasm`: `bash mk6.sh r6.c nudge_draw.wasm "-DPIXEL_STD=0.594 -DDETECT_MIN_SCORE=990.0"` (r5kc with
  PIXEL_STD 0.6 -> 0.594, DETECT_MIN_SCORE 1000 -> 990), sha256 6b16fe0b4459839d43fb67d8caf305d804254301dea6f6daee32362c185e0ed9, viobench check ok;
  heldout 0.5561 (r5kc 0.5865, other nudges 0.5565 / 0.5691 / 0.5376), pool2 0.5160 (r5kc 0.5477); peak 2,783,769 / 2,795,139 (r5kc 2,808,024 / 2,773,130).
- Clean rebuild (fresh `~/ws_r6ate_clean`, r6.c and r6x.c regenerated from r5.c and cmp'd): both sha256 reproduced.
