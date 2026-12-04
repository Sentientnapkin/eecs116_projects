# r4-vscexact: r1/r2 bit-exact kernels + VVP SIMD on snace_vsc

The output is bit-identical to the uploaded snace_vsc (sha256 3f6ba021..., server 0.3908 m @ 3,825,629): the same pose and
twist doubles on every frame of all 52 heldout_s3 flights. Only the instruction count per frame drops.

- Final wasm: `r4-vscexact.wasm`, sha256 `5413ab54d0d9e37151b06df42d3585dab3d5530f73dc910839099938b769c765` (700,360 B).
- heldout_s3 (52 flights): ATE 0.5865 = base_vsc on every flight (d = 0 exactly). Peak fuel 2,825,270 vs 4,085,256 (ratio
  0.692). Per-flight max ratio: median 0.717, worst 0.751. Estimated server peak 3,825,629 x 0.692 = 2,645,718, so
  `area_gain.py 2645718 0.3908` gives 4.212 (vs 3.996). At the worst per-flight ratio (0.751): 2.87M, giving 4.165.
- No training and no data sets are involved, so there is nothing to leak-check. twin120 was not used.

## Commands (source to wasm)
WSL with `~/.venv` (viobench). `H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r4-vscexact`,
`A=$H/../..` (agents/).
```bash
# 0. sources from origin/main 40cbcbed (Git Bash, repo root)
D=eecs116_vio/agents/exp/r4-vscexact/src
for f in solution.c CMakeLists.txt README.md snace_vsc.wasm; do git show origin/main:"Final Project/classical_vio/snace_vsc/$f" > $D/$f; done

# 1. base rebuild (no -D flags: solution.c fixes every setting; -O3 as in its CMakeLists)
bash $H/bld.sh $H/src/solution.c $H/base_local.wasm      # -> 162b84be82c33813 (committed: 3f6ba021, wasi-sdk 34 on Windows)
#    The sha differs (WSL toolchain, clang 23.1.0), but the output and the per-frame fuel are bit-identical on all 52
#    heldout_s3 flights (parity52_local_vs_committed.txt: ALL IDENTICAL, fuel +0.0% on every flight).

# 2. candidate (R2U=8 is the default iterations per chained pass)
bash $H/mk.sh $H/r4-vscexact.wasm                        # -> 5413ab54d0d9e371 (reproduced in a fresh workspace: WS=ws_r4vsc_clean)
#    = tools/patch_upd.py -> patch_gate.py -> patch_s.py  (the r2-fuelexact tools, copied unchanged)
#      -> tools/patch_vsc.py -> tools/patch_vvp.py -> r4.c
#      -> bld.sh r4.c OUT "" "-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
bash $H/mk.sh $H/x.wasm "-DR4_VVP=0 -DR4_SOB=0"          # -> ef130eae5dae834a = r4a.wasm (stage 1, r1/r2 port only)
viobench check $H/r4-vscexact.wasm                       # check: ok

# 3. parity + eval
P=parity52 bash $H/tools/par52.sh        # prof.py poses/fuel on heldout_s3 for committed / local / candidate, cmp.py bitwise,
                                         # then eval_set.sh for base_vsc (committed wasm) and r4-vscexact
python $A/paired.py r4-vscexact base_vsc
python $A/area_gain.py 2645718 0.3908
```
`bld.sh` (workspace `~/ws_r4vsc`, override with `WS=`) passes the `-mllvm` options as one CMake `SHELL:` group, because
CMake drops repeated `-mllvm` tokens from `target_compile_options`.

## What changed relative to snace_vsc
1. **r1 + r2 kernels** (switches R1_UPD, R1_GATE, R1_REM, R1_W18, R1_SBLK, R2_CHAIN, all default 1): blocked SIMD HP / S /
   Kt / P update in update(), H zero-column skip, the per-feature and per-line gate kernels (`r1_hph`), 8-term chained
   accumulators, and the IEEE-safe LLVM flags. The r2 patch scripts apply to vsc's solution.c unchanged (the vsc hunks
   don't overlap their anchors; the patched-vsc vs patched-base diff is the same 268 lines as vsc vs base).
2. **patch_vsc.py** (needed for exactness): vsc's SC_GATE divides `sigma2` by `fc_hw^2` before the feature gate builds S.
   The r1 gate patch puts `r1_hph(..., sigma2)` above that line, so it would use the unscaled sigma2. The fix moves the
   SC_GATE block in front of the r1_hph call, which restores vsc's order.
3. **R4_VVP** (patch_vvp.py): stage 1 left frame 0 as the new peak (about 3.0-3.46M: init detection 1.2M, vvp_inl
   0.7-1.0M, vvp_update 0.3-0.5M). vvp_inl now runs f64x2 over structure-of-arrays doubles (`(double)` of the stored
   floats). Each point gets the same IEEE operations as in the scalar code; the `wn < 1e-12` skip becomes an andnot mask.
   It also exits early once `c + remaining <= nbest`, which is exact because the caller only tests `c > nbest`.
4. **R4_SOB** (patch_vvp.py): the Sobel pre-filter of the VVP candidate scan runs as i16x8 integer SIMD over 8 sample
   pixels. The passing pixels go through the unchanged scalar body (a macro) in the same raster order, with the same
   `n < VVP_NMAX` stop.

| stage | heldout_s3 peak (prof.py) | notes |
|---|---|---|
| snace_vsc (committed / local rebuild) | 4,085,256 | both identical |
| r4a (r1/r2 port + patch_vsc) | 3,458k (-15.3%) | frame 0 (VVP) became the peak on warehouse flights |
| r4-vscexact (+R4_VVP, R4_SOB) | 2,825,270 (-30.8%), mean -27.7% | frame 0 max is now 2.52M |

The peak is now s3v3te-ro-9300636 frame 364 (MSCKF, 26 rows, plus 8 line gates: lr.gate 582k, HP 376k, P update 376k,
klt 285k, S 223k). This is the same structure that r2/r3 found to be at the compiler's limit for bit-exact code.

## Files
- `src/`: the origin/main snace_vsc sources (solution.c, CMakeLists.txt, README.md, the committed snace_vsc.wasm).
- `tools/patch_{upd,gate,s}.py`, `kgen.py`: the r2-fuelexact code generators (unchanged). `tools/patch_vsc.py` and
  `tools/patch_vvp.py`: new. `tools/par52.sh`: the parity and eval run. `tools/prof*.{py,sh}`, `cmp.py`, `an.py`,
  `mkprof*.py` (+ vvp names): profiling and parity. `prof/p_r4*.wasm`: PROF builds (regenerate with `tools/profsrc.sh`).
- `r4.c`: the generated source of the final build. `r4a.wasm`: stage 1. `base_local.wasm`: the local rebuild of the base.
- `parity52_*.txt`: per-flight bitwise parity and fuel (local vs committed, r4a vs committed, final vs committed).
- `agents/results/{base_vsc,r4-vscexact}__heldout_s3.json`: eval_set outputs.
