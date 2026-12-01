# r3-imgexact: image-front-end bit-exact fuel cut attempt (NULL RESULT)

Start point: r2-fuelexact (`agents/exp/r2-fuelexact`, sha `83c1957883af70b2...`). Goal was to cut PEAK fuel/frame
further with bit-exact SIMD on the image front-end (KLT / detect / pyramid / line gates) that r2 left uncut.

## Outcome (honest)
- Candidate `r3-imgexact.wasm`, sha256 `dadf22cac248056f20579a5d97ab40fe752f6eb9ee041c0291ff7a74c56386fc`.
- heldout_s3 (52 flights): ATE 0.6220, **bit-identical to base_gslv and to r2 on every flight** (paired d +0.0000,
  CI [0,0], "(bit-identical ATE)").
- Peak fuel **2,755,493** vs r2 2,758,550 (ratio 0.999, **-0.11%**) and vs base 4,077,458 (0.676).
  This is noise, not a real cut. **r2 remains the state of the art; this is a null result.**

## Why: the image front-end is already SIMD-saturated
A fresh PROF profile of the r2 build (6 flights, `tools/profsrc_r3.sh`; see peak-frame breakdown below) and a
disassembly of the hot kernels show that the premise "the image side was left uncut" is largely false — the base
author already hand-wrote SIMD for all of it, and r1's global IEEE-safe LLVM flags already cover its codegen:
- `klt_i` (KLT, biggest image phase, ~429k on the fo peak frame) is full int16 SIMD (q15 bilinear `kh`/`kv`,
  `i32x4.dot_i16x8`). Its inner loop is 43% `local.get`/`set`, but the disassembly shows that traffic is inherent
  SIMD dataflow (bilinear interp feeding the dot products), not redundant accumulator reloads r2-style chaining could
  remove.
- `build_pyramid` (211k, 1/frame) is SIMD (shuffle gray extract + `extadd_pairwise` 2x2 downsample).
- `detect` is the SIMD `F_DET` path (int gradient-product precompute + upper-bound prune); scalar `corner_score` is
  dead (only the `#else` fallback).
- `extract` is the `F_EXT2` f64x2 path. The learned net (`sn_conv0..3`, `sn_head`) — actually the **largest** peak-frame
  cost (~1.18M of the 3.11M fo peak) — is already int16-SIMD, fully unrolled, and inlined; its 8 live accumulators are
  fed by one shared sample-load, so r2's single-accumulator operand-stack chaining does not apply.

## Falsifying test that was run
Since the static analysis said there was no reducible local traffic, the measured test was an IEEE-safe codegen-only
flag bump (more aggressive unroll; unrolling cannot reorder float ops, so parity is guaranteed): built with
`-mllvm -unroll-threshold=6000 -mllvm -unroll-max-count=32` (r2 used 3000 / 16). If the hot loops had untapped codegen
headroom, peak would drop. It did not (-0.11%), confirming saturation. No source kernel was changed, so nothing had to
be reverted for breaking parity.

## Commands (Git Bash; prefix wsl.exe with MSYS_NO_PATHCONV=1)
```bash
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r3-imgexact
# src/ copied verbatim from r2-fuelexact (= origin/main gen3/preserved_best/{base_sn.c,flags.txt} + gslv wasm).
# tools/, mk.sh, bld.sh copied from r2 and repathed to r3-imgexact (ws_r3ie workspace); r2.c -> r3.c.

# 1. reproduce r2 exactly from the copied source BEFORE any change (verified):
bash $H/mk.sh $H/repro_r2.wasm                      # -> 83c1957883af70b2  == r2-fuelexact

# 2. candidate: same source, IEEE-safe unroll bump only:
F2X="-mllvm -disable-lsr -mllvm -unroll-threshold=6000 -mllvm -unroll-max-count=32 -mllvm -inline-threshold=1000" \
  bash $H/mk.sh $H/r3_unroll32.wasm                 # -> dadf22cac248056f
cp $H/r3_unroll32.wasm $H/r3-imgexact.wasm

# 3. falsifying eval (heavy lock) + parity/fuel:
bash $A/eval_set.sh $H/r3-imgexact.wasm r3-u32      # check ok; ATE 0.6220; peak 2,755,493
python $A/paired.py r3-u32 base_gslv                # bit-identical ATE, peak ratio 0.676
python $A/paired.py r3-u32 r2-fuelexact             # bit-identical ATE, peak ratio 0.999

# profile used to pick targets:
bash $H/tools/profsrc_r3.sh $H/r3.c base            # per-phase peak-frame fuel
```
`mk.sh` runs the r1/r2 pipeline (`patch_upd.py` -> `patch_gate.py` -> `patch_s.py` -> `bld.sh`). `F2X` overrides the
default F2 flags; governor cost constants (flags.txt) unchanged. No training, no test data touched (fixed GSLV wasm).

## Peak-frame phase breakdown (r2 build, top-10-frame mean share)
klt_i 9.9%, upd.Pupd 9.4%, build_pyramid 7.5%, detect 6.6%, line_detect 6.0%, sn_conv0 5.7%, sn_prep 5.3%,
esearch 5.0%, sn_conv2 4.2%, sn_conv1 4.1%, upd.HP 3.9%, sn_gray 3.5%, lr.gate 3.1%, sn_head 2.8% (net sn_* together
dominate the peak; all already SIMD).

## For the verifier
- Re-check parity: `eval_set.sh` + `paired.py r3-u32 base_gslv` must say "(bit-identical ATE)" (it does, 52/52).
- Peak 2,755,493 is within noise of r2 (2,758,550); do **not** treat this as a real improvement. Recommend keeping
  r2-fuelexact as the candidate. r3's only change is two LLVM unroll numbers; output bytes differ from r2 but poses are
  bit-identical.
