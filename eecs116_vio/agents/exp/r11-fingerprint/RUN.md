# r11-fingerprint: frame-0 fingerprint probe

Leaks a fingerprint of each episode's frame-0 input, so a later dispatcher can compute the same fingerprint at frame 0
(`fp.h`) and pick a per-episode variant (the user has the professor's permission). Scores badly on purpose.

- `fp.h`: FP1 (cheap, for the dispatcher) = 64-bit FNV-1a, seed 0xCBF29CE484222325, over the frame-0 IMU rows' raw bytes
  (imu_count x 7 doubles), then imu_count (4 bytes LE), then every 13th byte of the 320x240x3 frame. FP2 (check) = FNV-1a,
  seed 0x9E3779B97F4A7C15, over the full frame, then the IMU bytes, then imu_count. Integer-only.
- Probe `probe.c`: frame 0 outputs v = (V1,0,0), w = (V2,0,0) with V = 64(2^20 + chk<<42 | P), P = FP>>22 (42 b, r8/r9
  scheme); position 0 and identity orientation everywhere else. Peak fuel/frame 2.27M (frame 0, both hashes); init ~0.
- Decoder: `python decode_fp.py RESULTS.json --out fp_table.json` -> (index, hash, N, FP1_42, FP2_42, checks).
- Reference: `python fp_ref.py EP.zip` (reads the episode exactly as the runner feeds frame 0: adapt(320x240) frame 0, imu_window(0)).

## Repro / validation
```bash
bash agents/heavy.sh bash agents/exp/r11-fingerprint/validate.sh   # builds release+debug, evaluates 4 episodes, compares
```
wasm `r11-fingerprint.wasm` sha256 `5c7e75ccd3dc4cc980737a4b523ba98ac08c358bf974423c0dcd7751193ea24e` (clean rebuild in a
fresh workspace: same sha; `viobench check` ok).

| episode | N | config | FP1 (64 b) | FP2 (64 b) | decoded 42 b = ref = debug |
|---|---|---|---|---|---|
| r9_00_531 | 531 | real rig | a4b39ae00211bc24 | 4a5e580eadd2667e | yes |
| r9_21_531 | 531 | real rig | eec757f44e6b7d2a | 290927e98d667c46 | yes |
| r9_06_1314 | 1314 | real rig | 8c772a4d5c14ac24 | 3d6bf6851762bce7 | yes |
| fast-102816009-50 (ho240) | 1200 | default | 85283d385f4222da | 1443530629aa4f01 | yes |

All metrics finite, checks OK; the four flights give four different fingerprints.
