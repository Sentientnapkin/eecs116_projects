# r7-depthoracle: ceiling of a per-feature metric-depth prior on snace_vsc (r5kc)

Question: how much would a per-feature metric-depth prior (what the friend's depth CNN, origin/main 13c4df32, could
give) lower r5kc's ATE? Oracle experiment only. The arm wasms carry a GT table and are **not submittable**.

## What changed relative to r5kc
Starting point: `exp/r5-deadskip` (r5kc = `r5.c` built with `-DR5_PRE=0`, sha 584c2639…). Copied here: `r4.c`, `r5.c`,
`src/`, `bld.sh` (workspace `~/ws_r7dep`), `tools/patch_*.py`, `tools/kgen.py`. `mk.sh` regenerates `r4.c` and `r5.c`
from `src/solution.c` (cmp checks) and then applies `tools/patch_dep.py` -> `r7.c`.

`tools/patch_dep.py` re-implements the teammate's i3 `or_feat` hook (`git show origin/main:gen3/research/i3/src_or.c`,
lines ~31043-31192; driver `gen3/archived_prototypes/vio_loop2/learned/run_depth_queue.py`), behind `-DODEP=1`:
- **GT mechanism (same as the teammate's):** GT side data compiled into the wasm. The teammate `#embed`ded `or_tab.bin`
  (`gen3/research/i3/tools/gen_tab.py`) and matched the flight on its first IMU row. Here `tools/gen_tab.py` writes
  `or_tab_h52.h` (C arrays: per flight the first delivered IMU row's accel as the key, and per frame the frame time and
  `Episode.camera_poses_world()`), which is pasted into the source. The guest matches the flight on its first IMU row
  (52/52 matched) and the frame index on `t` (0 misses over 62,400 steps). Each clone records its frame index.
- **Hook in the point-feature `feature_rows`** (lines and edgelets untouched): re-triangulate the track with GT camera
  poses (midpoint + 3 Gauss-Newton steps, conditioning check lmin < 1e-5 lmax). If the GT reprojection RMS is <= 2 px,
  append one row on the anchor (oldest in-window) clone's depth before the null-space projection, weighted to the
  pixel-row scale exactly as in src_or.c: `dz = dt*exp(b)*(1+e)`, modeled sd `ODEP_SD*dt`.
  e ~ N(0, ODEP_IID), drawn per feature from a hash of (anchor clone id, first pixel's bits, seed). The bias is
  b = ODEP_SH*g_episode + ODEP_PF*g_anchorframe. Seed ODEP_SEED=1 for all arms.
  59% of the features that reach the hook get a row (the rest fail the GT RMS or conditioning check).
- **Difference from the teammate:** the teammate's hash used `o->tid` of the local `Obs o` copy, which `feature_rows`
  never fills (always 0). Its "iid" noise was therefore shared by all features with the same anchor clone (a
  per-anchor-frame error). Here the iid arms really are per feature.
- `ODEP_CAL=1` (an extra arm, not in the teammate's code): estimate the depth-scale bias online as an EMA (rate 0.02,
  per-sample step clipped to ±0.5) of log(measured depth / filter depth), divide it out, and add rows only after 50 samples.
- With `ODEP=0` the build is byte-identical to r5kc (sha 584c2639…, same as `exp/r5-deadskip/r5kc.wasm`).

## Commands (WSL, `~/.venv` with viobench; H = this folder as /mnt/c/...)
```bash
A=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents; H=$A/exp/r7-depthoracle
cd $H && python tools/gen_tab.py tools/heldout_s3.txt or_tab_h52.h      # GT table, 52 flights / 62,400 frames
bash $A/heavy.sh bash $H/tools/build_arms.sh ref iid10 iid20 shared20 perframe15 shared20cal perframe15cal
#   each: bash mk.sh ARM.wasm "<-D flags, see tools/build_arms.sh>" + viobench check (all ok)
bash $A/eval_set.sh $H/ref.wasm r7_ref                                    # reference = local r5kc rebuild
bash $H/tools/eval_arms.sh iid10 iid20 shared20 perframe15 shared20cal perframe15cal   # tags r7_<arm>
python $H/tools/arms.py r7_ref r7_iid10 r7_iid20 r7_shared20 r7_perframe15 r7_shared20cal r7_perframe15cal
bash $H/tools/counters.sh r7_iid10                                        # flight match / depth-row counters (guest stderr)
```
Arm flags (`tools/build_arms.sh`):
| arm | flags |
|---|---|
| iid10 | ODEP=1 ODEP_SD=0.10 ODEP_IID=0.10 |
| iid20 | ODEP=1 ODEP_SD=0.20 ODEP_IID=0.20 |
| shared20 | ODEP=1 ODEP_SD=0.20 ODEP_IID=0.05 ODEP_SH=0.20 |
| perframe15 | ODEP=1 ODEP_SD=0.18 ODEP_IID=0.10 ODEP_PF=0.15 |
| shared20cal / perframe15cal | the same as above + ODEP_CAL=1 |

No training, so there is no training set and nothing to leak-check. Only heldout_s3 (52 flights) was evaluated. twin120 was not used.

## Results (heldout_s3, 52 flights, paired vs r7_ref = r5kc rebuild, mean ATE 0.5865, median 0.5325)
See `arms_heldout52.txt`.

| arm | mean ATE (% vs ref, boot 95% CI) | median (%) | W/L | rows/flight |
|---|---|---|---|---|
| ref (r5kc rebuild, 584c2639) | 0.5865 | 0.5325 | | 0 |
| iid10 | 0.4358 (-25.7%, -31.2..-19.6) | 0.3930 (-26.2%) | 43/9 | ~824 |
| iid20 | 0.4631 (-21.0%, -28.7..-12.6) | 0.3749 (-29.6%) | 41/11 | ~823 |
| shared20 (episode log-bias 0.20 + iid 5%) | 0.8958 (+52.8%, +15.2..+102.8) | 0.6302 (+18.3%) | 24/28 | ~816 |
| perframe15 (anchor-frame log-bias 0.15 + iid 10%) | 0.5288 (-9.8%, -18.9..+0.6) | 0.4469 (-16.1%) | 32/20 | ~827 |
| shared20cal (+ online scale removal) | 0.6189 (+5.5%, -8.6..+22.6) | 0.5000 (-6.1%) | 27/25 | ~775 |
| perframe15cal | 0.6809 (+16.1%, +4.7..+29.8) | 0.5635 (+5.8%) | 19/33 | ~774 |

All flights matched (52/52). Frame-time misses: 0. The depth-row counters (`tools/counters.sh`) are summed at the
300-step log lines, so they slightly undercount. Peak fuel is not meaningful for these arms (it includes the oracle overhead).
Falsifier (iid10 < -8%): passed. Reading: the filter absorbs a shared depth-scale error as metric scale (unaligned ATE),
so a CNN with a per-episode scale bias makes things worse. Online scale removal against the filter's own depths cancels
most of the gain (circular). Only per-feature/per-frame errors that are close to zero-mean help.
Applied to the server's 0.391: perframe15 -> ~0.353 (beats the 10M bar of 0.360, but its CI includes 0), iid10 -> ~0.290.
`sha256.txt` lists the wasm hashes. With the final patch_dep.py (after the rel edits below), ref still rebuilds to 584c2639… . iid10 now builds to c6915ed9… (the table carries one more array and the code layout changed) instead of 38b1d94c…, but its per-flight ATE is identical on 52/52 (`results/r7_iid10orig` vs `r7_iid10`).

## rel: relative (scale-free) depth priors (coordinator follow-up)
Question: does a prior that only constrains depth RATIOS within a frame help? Shared per-frame and per-episode CNN
biases cancel in those ratios. **Result: kill.** rel10 (the ideal relative ceiling) is -2.6% on the mean, under the 8% falsifier.

Implementation (`-DODEP_REL=1`; edits applied to `tools/patch_dep.py` by `tools/add_rel.py` then `tools/add_rel2.py`;
the pre-rel patch is kept as `tools/patch_dep_abs_backup.py`; `gen_tab.py` now also writes `od_scene[]` from the flight name):
- Measurement: z_i = log(d_i^GT) + b_frame + b_episode + e_i, with b_frame = ODEP_PF*g, b_episode = ODEP_SH*g,
  e = sigma*g, and with probability ODEP_OUTP, e = ODEP_OUTK*sigma*g.
- Pre-pass over each update batch (`od_prepass`), using filter quantities only:
  - Each triangulated point feature takes its depth frame as the observing clone shared by the most features of the
    batch (ties go to the newer clone). With the oldest clone as anchor, only about 6 rows per flight formed a group.
  - Within each depth frame, drop |log(z / filter depth) - frame median| > ODEP_DGATE.
  - Keep a frame only with >= ODEP_NMIN depths.
- In `feature_rows`, the row is w*(z - log d_est(filter)), with Jacobian (1/d) * (depth Jacobian) and w = (PIXEL_STD/fx)/ODEP_SD.
  The b coefficient (w) is carried through the per-feature null-space projection like the residual.
  The chi2 gate adds ODEP_VB * hb hb^T to S.
- In `build_rows` (`od_elim`), each frame group's b column is removed with one Householder over the group's stacked
  rows, and the pivot row is dropped. This is the exact elimination of an unknown per-frame bias (n-1 rows of information).
- Limit: b can only be eliminated among features updated in the same batch, so only 14% (NMIN=3) or 57% (NMIN=2) of
  the valid oracle depths become rows.

```bash
bash $A/heavy.sh bash $H/tools/build_arms.sh rel10 rel10_n2      # flags in tools/build_arms.sh (relcnn* arms defined, not run)
J=5 bash $A/eval_set.sh $H/rel10.wasm r7_rel10                    # J=5: an 8-worker run hit ENOMEM on 7 flights
bash $H/tools/eval_arms.sh rel10_n2
python $H/tools/arms.py r7_ref r7_rel10 r7_rel10_n2               # -> arms_rel_heldout52.txt
```
| arm | flags | mean (% vs ref, 95% CI) | median % | W/L | ro / wa / fo % |
|---|---|---|---|---|---|
| rel10 | REL SD .10 IID .10 PF .5 VB .25 DGATE .3 NMIN 3 | 0.5712 (-2.6, -10.8..+6.1) | -11.4 | 30/22 | +3.8 / +0.3 / -21.7 |
| rel10_n2 | the same, NMIN 2 | 0.5653 (-3.6, -10.7..+3.7) | -4.0 | 27/25 | -8.1 / -0.9 / +1.1 |
| relcnn, relcnn_s5, relcnn_wa | not run (falsifier) | | | | |

For comparison, absolute iid10 by scene: ro -17.0 / wa -31.4 / fo -34.1%. Almost all of the absolute prior's gain is
metric scale, and that is exactly what a relative prior throws away.
