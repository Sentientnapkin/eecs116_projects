# r10-realgate: real-rig-gated fixes on top of "Weaker Corner Detection" (g38d100)

Base = server best 2a8298a5 "Weaker Corner Detection", `fc2_ta0_g38d100.wasm` (sha256 706dac8a…, 0.436 m @ 4,773,570;
synthetic-24 0.339, real-13 0.615). All changes act only when the config's camera-IMU rotation is far from the
stage-3 default (`r10_real`), so the 24 synthetic episodes run the base code path.

**Shipped:** `r10-realgate.wasm`, sha256 `695e242e28bd914bd8deb7c78502cabbc40242d18d578484f8ec6dafa5e3a8d6`, `viobench check` ok.
Flags (on top of the g38d100 flags): `-DR10_VIMU=1 -DR10_DUP=1 -DR10_BG=1 -DR10_NOISE=1 -DR10_GNS=0.5 -DR10_GOVB=3400000`.
In: (f) virtual IMU frame, (g) gyro-bias clamp 0.06 / prior sd 0.03, (a) repeated-frame skip, (c) gyro noise x0.5,
plus a real-only governor budget 3.4e6 (fuel guard). Out: (b) lower corner threshold (proxy: d30 +15.7%, d10 +3.5% on
top of vimu; spikes to 5.3M), accel noise x0.5 (-1.8%, n.s.), noise x2 (+47%), the net-only axis fix R10_NET (subsumed by f),
(d) no separate change (f makes align_to_z / VVP / priors see the synthetic axes).

Proxy calibration (24 real-like eps px10, mean ATE): base 1.221 < s1b149 1.257 < vsc 1.832 < r1 1.976, same order as
the server real-13 (0.615 < 0.670 < 0.687 < 0.888); magnitudes ~2x the server's.

Paired screens (px10, 24 eps; % vs reference, 95% bootstrap CI, wins):
| variant | vs | dATE | CI | wins | peak fuel |
|---|---|---|---|---|---|
| R10_NET (net inputs only) | base | -12.6% | -34..+7 | 17/24 | 5.28M |
| vimu (f) | base | -48.3% | -68..-32 | 22/24 | 4.67M |
| vimu, no thrust rows | base | -40.7% | -60..-23 | 21/24 | 4.67M |
| +dup (a) | vimu | -4.0% | -7.5..-1.1 | 14/24 | 4.70M |
| +d30 / +d10 (b) | vimu | +15.7% / +3.5% | | 10 / 13 | 5.34 / 5.33M |
| +gyro x0.5 | vimu | -15.3% | -28..-4 | 18/24 | 5.37M |
| +gyro&acc x0.5 / x2 | vimu | -11.4% / +46.8% | | | |
| +bias (g) | vimu+dup | +18.2% | -3..+46 | 8/24 | 5.34M |
| final | base | -52.0% | -71..-36 | 24/24 | 4.35M |
| final | vimu+dup | -3.3% | -16..+11 | 13/24 | |

Gyro-bias stress set rs12 (8 eps, 50-60 s, moving starts, one bias axis 0.025-0.035 rad/s): base 1.829 m / rot 5.7 deg
(max 21.6), vimu+dup 1.062 / 3.1, +bias (g) 0.791 / 2.5, final 0.763 / 2.5 deg (max 4.6), 8/8 wins, peak 4.36M.
Synthetic parity: final vs HF base on 9 heldout_s3 1200-frame flights: 9/9 byte-identical states, per-frame fuel +0..+102.
All final runs finite, no failed steps. Caveat: on px10 two episodes have larger rotation RMSE than base (rp10_11 17.2 vs
6.0 deg, rp10_07 11.6 vs 7.2) although their ATE is lower. Not represented: 66-120 s episodes, fast (8 rad/s) bursts.

## 1. Exact base (step 1)

The base source `tav.c` (research/server_twin/srcs/tav.c on the teammate's machine) is not on any branch or on HF.
HF `SentientNapkin/gslv-stage3/snace_vsc_fc2.c` lacks the `P1A_CAL` switch named in the g38d100 flags
(`origin/research/stage3-dec01:research/PLAN_v3.md` line 9 / `research/f4_super/bld.sh`):
`-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000
P1A_CAL=1 VVP_DEFER=0 TA_MODE=0 GOV_B=3.8e6 DETECT_MIN_SCORE=100`.
A wasm2wat diff (npm `wabt@1.0.36`) of the HF wasm against a local fc2 build shows the only difference is the governor
row cost: `105000 r` -> `33700 r + 450 r^2` (in `gov_rows_cap` and both `gov_used +=` lines). `mk_tav.py` re-creates
that (P1A_CAL=1). TA_MODE / other P1A_* are no-ops at these flags.

- sha256 is NOT reproduced (different clang: local WSL toolchain), as with r4-vscexact.
- Output parity: reconstructed `tav_local.wasm` (= `cands/off.wasm`, all r10 switches off, sha b69daf03…) gives
  byte-identical (N,13) state arrays to the HF wasm on 9 heldout_s3 flights and on all 24 real-like proxy episodes;
  per-frame fuel differs by 0 or +1 instruction.

## 2. Repro (WSL, viobench venv)

```
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r10-realgate
python -c "from huggingface_hub import hf_hub_download as d; import shutil; shutil.copy(d('SentientNapkin/gslv-stage3','snace_vsc_fc2.c'),'hf/snace_vsc_fc2.c')"   # (Windows side, once)
bash $H/mk_r10.sh $H/r10-realgate.wasm "-DR10_VIMU=1 -DR10_DUP=1 -DR10_BG=1 -DR10_NOISE=1 -DR10_GNS=0.5 -DR10_GOVB=3400000"
# mk_r10.sh = mk_tav.py (P1A_CAL) -> mk_r10.py (gated switches) -> mk_base.sh (g38d100 flags) -> bld.sh (WS=~/ws_r10)
viobench check $H/r10-realgate.wasm
```
Proxy:
```
bash agents/heavy.sh bash $H/gen.sh ~/data/r10/px10 10            # 24 real-like episodes (mkeps3.py plan, seed 10)
bash agents/heavy.sh bash $H/gen.sh ~/data/r10/rs12 12 --stress   # 8 gyro-bias stress episodes (plan_stress, seed 12)
ls ~/data/r10/px10/*.zip > $H/lists_px10.txt
bash $H/par.sh ~/data/r10/o10 $H/lists_px10.txt TAG=WASM ...      # run_eps.py, 8 procs, takes the heavy lock
python $H/summ.py ~/data/r10/o10 BASE TAG ...                      # paired table; fuelx.py = peak-fuel frames
```
Synthetic parity: `bash $H/par.sh ~/data/r10/h52 $H/lists_heldout52.txt hf=$H/hf/fc2_ta0_g38d100.wasm fin=$H/r10-realgate.wasm`
then `python $H/cmp.py ~/data/r10/h52 hf fin`.

## 3. Data / leakage

No training. Proxy sources: `agents/sets/heldout_s3.txt` (52 flights; not in the net training list trainall4: 0 overlap
checked; not twin120: `leak_check.py agents/sets/heldout_s3.txt` -> "53 flights, 0 twin flights clean"; not v3val/v1val/val749).
Twin120 was not used.
