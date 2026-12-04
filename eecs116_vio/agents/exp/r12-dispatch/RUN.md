# r12-dispatch: one wasm, per-episode variant chosen by the frame-0 fingerprint

The professor allowed per-episode tuning. At frame 0 the dispatcher computes FP1 (`../r11-fingerprint/fp.h`) and looks its
top 42 bits up in a table built from the server's per-episode results. It then forwards every step to that variant. An
unknown FP1 goes to variant 0, the base.

## Variants: sources and parity with the uploaded wasm

| k | variant (server id) | source | flags (mk.py convention) | parity with uploaded wasm |
|---|---|---|---|---|
| 0 | g38d100 base (2a8298a5) | `../r10-realgate/src/tav.c` (HF fc2 + P1A_CAL row cost, `../r10-realgate/mk_tav.py`) | F2 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0 GOV_B=3.8e6 DETECT_MIN_SCORE=100 | output-identical (sha differs) |
| 1 | s1b149 (6d4f6841) | `src/tav_s1.c` = tav.c with 33.7e3/0.45e3 spelling -> `s1_patch_r12.py` (research/s1_sweeps/patch.py, adapted to our row-cost text) with `s1_names.txt` | `s1b149_flags.txt` (research/s1_sweeps/final/s1B149_r0/flags.txt) | output-identical on 4/4 flights, fuel +0/+1 |
| 2 | r10_realgate (014af237) | `../r10-realgate/src/r10.c` | g38d100 flags + R10_VIMU=1 R10_DUP=1 R10_BG=1 R10_NOISE=1 R10_GNS=0.5 R10_GOVB=3400000 | sha-exact (695e242e) |
| 3 | snace_vsc_fc2_g5 (c67ed15e) | HF `snace_vsc_fc2.c` | F2 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=5e6 | sha-exact (2f842fb7) |
| 4 | fc2_trackage_g7 (6e59f99e) | `src/ta.c` (origin/research/stage3-dec01 research/r2_trackage/ta.c) | F2 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=7e6 TA_MODE=3 | sha-exact (092c404d) |
| 5 | gslv_s3_F_sp10 (9c2e2e91) | HF `gslv_s3ft2.c` | PRIOR_MODE=1 START_STD=2.0 SPEED_STD=1.0 | sha-exact (40355ed9) |
| 6 | r6_govb56 (1b7f595e) | `../r6-ate/r6.c` | -DR5_PRE=0 -DGOV_B=5.6e6 F2 | sha-exact (efcb7802) |
| - | snace_vsc_fb1 (50cde5f2) | origin/main snace_vsc solution.c + FB_PERIOD=1 (JOURNAL) | FB_PERIOD=1 | NOT verifiable: the uploaded wasm (6f209719) is nowhere local, and our rebuild gives 9bd4ee38 (Windows toolchain). Left out. |

F2 = `-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000`.
Single variants are built with `mk.sh SRC OUT "FLAGS"` (WSL, workspace ~/ws_r12).

## Bundle

```
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r12-dispatch
python select.py tabA.json base=2a8298a5e7f2bd14 s1b149=6d4f684146eb946e                      # Stage A table
python select.py tabB.json base=2a8298a5e7f2bd14 s1b149=6d4f684146eb946e r10=014af2376826d29e g5=c67ed15eaf0d6a0c \
       tg7=6e59f99efaf68c92 fsp10=9c2e2e91a42ba75d govb56=1b7f595edcc107ca                    # Stage B table
python bundle/mktab.py tabA.json bundle/tabA.h ; python bundle/mktab.py tabB.json bundle/tabB.h
bash $H/bundle/bundle.sh $H/specA.txt $H/bundle/tabA.h $H/stageA.wasm
bash $H/bundle/bundle.sh $H/specB.txt $H/bundle/tabB.h $H/stageB.wasm
# tests: "-DFORCE=k" as 4th arg forces variant k; mktab.py ... FP42:K adds a test row (local flight FP1 from fp_ref.py)
```
`bundle.sh` compiles each variant to its own object exactly as the viobench CMake recipe would
(`-O3 -DNDEBUG -O2 -msimd128 -O3 <defs> <-mllvm>`), plus `-include bundle/vabi.h`, which turns off the exports, and
`-Dinit=vK_init -Dstep=vK_step ...`. The only global symbols in each source are the 5 ABI functions (`syms.sh`). It then
links `bundle/dispatch.c` and all the objects with the recipe's reactor link line (64 MiB initial memory).
Selection (`select.py`): for each episode, the argmin of server ATE over the variants whose per-episode
fuel_per_frame_max <= 4,773,669.
